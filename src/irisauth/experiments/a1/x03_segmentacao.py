"""X03: a mesma rede do sistema A sobre a íris localizada pelo open-iris (EXTENSÃO, post hoc).

**EXTENSÃO, post hoc.** A especificação, que este módulo implementa, é
``docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md`` (parte X03: seções 4.4 a 4.11, 5.2, 5.3,
6.4, 7.3 a 7.9, 8 e 9); o plano é ``docs/registros/extensao_a1_20261120/PLANO.md`` e os parâmetros ficam na seção
``x03_segmentacao`` de ``configs/extensao_a1.yaml``. É um plano de análise fixado em cópia local com hash antes dos
escores novos, sem registro externo. Nada aqui é confirmatório, nenhum resultado registrado muda e nenhuma decisão das
seções 1 a 18 de ``docs/protocolo.md`` é refeita. A implementação foi escrita por um agente de IA.

Braços: A0 (sistema A registrado, só lido), B (open-iris registrado, só lido), S1 ``seg_recorte`` (recorte da íris),
S2 ``seg_mascara`` (recorte mascarado) e C ``olho_inteiro_geo`` (olho inteiro, treino só com as imagens com
geometria). Os treinos e as avaliações dos braços são feitos por ``irisauth.models.train`` e
``irisauth.experiments.e1_run`` com os arquivos de variante de ``configs/variants/a1/``; este módulo tem três etapas:

* ``r0``: depois de montado o cache segmentado e antes do primeiro treino. Controles CR0, CR3, CR4 e CR5, o ``R0`` de
  cada braço (EER de pixels, seção 4.5) e ``cache_resumo.csv``.
* ``controle_c``: depois da avaliação do fold de índice 0 de C. Aplica a regra 4.8 (extensão do braço C) e grava a
  decisão com data e hora.
* ``analisar``: controles CR0 e CR6 a CR11, métricas, contrastes com bootstrap, rótulos e frases da seção 7, tabelas,
  figuras e relatório. Regras de agregado, de fold sem modelo, de incerteza e do prazo no relatório:

  - X03, AJUSTE de 21/11/2026 (adendo 7, D5): um contraste com um fold só fica sem agregado só quando envolve o braço
    C (C-A0, S1-C e S2-C) e a extensão de C não foi lançada (seção 7.7: nenhum fold de índice 1 a 4 de C com
    ``train.log`` ou com modelo). Nos outros casos com um fold só, sai o agregado parcial da seção 4.11 com k = 1
    ("agregado parcial, 1 de 5 folds"), sem o intervalo t, e as frases de 7.4, 7.5, 7.6 e 7.8 saem no singular. O
    corte de S2 da seção 9.4, item 3, não está implementado: exige adendo, que dirá como relatar.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D6): a frase de 7.9 de fold sem modelo sai também para C, só nos folds de
    índice 1 a 4 lançados (``train.log``) e sem modelo. Fold de C não lançado não é fold sem modelo.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D7): com algum agregado parcial no relatório, a lista de incerteza ganha
    uma frase sobre o intervalo t e o mesmo sinal nos k folds com modelo; sem agregado parcial, a lista não muda.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D8): nas frases e nas linhas do relatório que mostram o prazo da seção 4.8,
    a data sai por extenso ("29/11/2026, às 20h00 (hora de Brasília)"), derivada da chave ``prazo_extensao_c``; os
    CSV mantêm o valor ISO da chave.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D10): numa frase que embute entre parênteses um rótulo com o sufixo do
    agregado parcial (a de S1 − C em 7.7), sai "({rótulo}; agregado parcial, k de n folds)", sem parênteses aninhados.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D11): dentro de parênteses, o prazo por extenso sai "29/11/2026, às 20h00,
    hora de Brasília" (a frase "por prazo" de 7.7, a faixa da análise provisória, a linha da decisão da regra 4.8 e a
    mensagem de recusa); fora deles, como na D8, e também na frase de ``controle_c.json``. Valores em CSV e em campos
    JSON continuam ISO.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D12): fold de índice 0 de C sem modelo é relatado (seção 4.11): a frase de
    7.9 sai também para ele, a seção 7.7 traz a frase fixa adversa e nenhum contraste com C é calculado.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D13): nas frases de 7.9 e na de incerteza da D7, o número de folds é o do
    perfil (``layout.folds``), não um 5 fixo; com m = 0, "O braço {b} não tem agregado."
  - X03, AJUSTE de 21/11/2026 (adendo 7, D14): com um único fold com modelo (k = 1), a frase que começava por "Em
    média," (7.4, leitura reject, "maior") começa por "No único fold com modelo,".
  - X03, AJUSTE de 21/11/2026 (adendo 7, D15): G3 (b) com R0 ausente ou não finito sai "não lido", nunca "passa", e a
    frase de 7.9 "atendeu aos critérios" dá lugar a "No Fold 1, o critério {Gx} do braço {b} não foi lido ({motivo})."; a
    análise provisória lê o ``r0_por_braco.csv`` e o registro da etapa controle_c da pasta oficial do bloco (só
    leitura), quando existem; a análise final recusa rodar sem um deles.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D17): na análise final, o registro de falha da etapa controle_c só é aceito
    quando o fold de índice 0 de C não tem modelo (sem ``model_meta.json``); com modelo de C nesse fold, a análise
    exige o registro de sucesso da etapa, com a decisão da regra 4.8, e sem ele recusa rodar e manda rodar de novo a
    etapa controle_c.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D18): com mais de um critério não lido no mesmo braço, uma frase fixa só: "No
    Fold 1, os critérios {lista} do braço {b} não foram lidos ({motivo})." ("G1, G2 e G3", "G2 e G3"; G3 com as três
    partes não lidas conta como um critério só), com o motivo sem parênteses internos; com um só, a frase da D15.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D19): com o braço C sem modelo no Fold 1, no lugar da frase condicional de 7.4
    sobre o limite de 0,30 p.p., a frase fixa ``FRASE_74_SEM_MODELO_C0``, nos mesmos casos em que a condicional
    sairia se houvesse C.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D20): sempre que C tem modelo no Fold 1, a seção 7.7 do relatório mostra o
    contraste S1 − C do Fold 1 (pares em comum, a leitura da frase de extensão) com o intervalo desse fold e sem
    rótulo agregado; sem modelo de S1 nesse fold, a frase de que o contraste não pôde ser calculado.
  - X03, AJUSTE de 21/11/2026 (adendo 7, D21): com a extensão de C feita e S1 sem nenhum modelo, a frase de extensão de
    7.7 termina com "O contraste S1 − C não pôde ser calculado, porque o braço S1 não produziu modelo."
  - X03, AJUSTE de 21/11/2026 (adendo 7, D22): o 5 fixo de "5 folds" nas frases de 7.4 a 7.6 com agregado completo e o
    da função ``_parcial`` passam a ser o número de folds do perfil (5 no perfil completo).
  - X03, AJUSTE de 22/11/2026 (adendo 11, D23): todo contraste sem par usado (``n_genuinos_usados`` = 0, ou
    ``n_impostores_usados`` = 0, ou ``n_validas`` = 0), num fold ou no agregado, no Thousand, no Interval e no Lamp,
    recebe o rótulo "não calculado" (nunca "inclui zero" nem outro dos três rótulos de 7.3), com os campos numéricos
    do resultado vazios (estimativas, diferença, intervalos, erro padrão e contagens de folds abaixo e acima de zero);
    as contagens que mostram a falta de par (``n_genuinos_usados``, ``n_impostores_usados``, ``n_validas``) ficam. No
    agregado, o fold sem par conta como ausente (o agregado parcial da D5 não o conta como fold com modelo para o
    contraste); sem nenhum fold com par, a linha agregada sai "não calculado". A frase que citaria o número e o rótulo
    desse contraste diz, no lugar do número e da conclusão, que a diferença "não pôde ser calculada: não há par em
    comum entre os dois sistemas nesse conjunto". A frase de 7.9 não muda.
  - X03, AJUSTE de 22/11/2026 (adendo 11, D24): com o resumo do X02 presente e ``pode_comecar`` falso, as etapas que
    chamam ``bases_na_avaliacao`` (``r0`` e ``analisar``) param com o motivo do resumo ("pelo resumo do X02 o X03 não
    pode começar: …") também nos perfis que não são de resultado; "o cache segmentado do Thousand não existe" fica só
    para quando o resumo deixa começar (ou não existe, fora do perfil de resultado) e falta o cache.

Comandos oficiais (no formato de ``docs/execucao_dados_reais.md``, seção 1.1: cópia congelada, na tomada, tampa
aberta, um trabalho pesado por vez, todo comando dentro de ``caffeinate -i -m -s nice -n 10``)::

    scripts/freeze_code.sh a1_x03                     # depois de preencher e conferir configs/extensao_a1.yaml
    COPIA=execucoes/<AAAA-MM-DD_HHMM>_a1_x03          # a pasta impressa pelo comando acima
    # CR0, antes e depois de cada etapa
    shasum -a 256 -c data/manifests/registro_sha256.txt
    shasum -a 256 -c --quiet docs/registros/pacote_reproducao/SHA256SUMS_ARTEFATOS_A.txt
    shasum -a 256 -c --quiet docs/registros/pacote_reproducao/SHA256SUMS_ARTEFATOS_B.txt
    git status --porcelain -- results/full/e1 results/full/e2 results/full/e1_variantes results/full/baseline
    # 1. cache segmentado (a geometria vem do X02: artifacts/full/a1/x02_geometria/) e CR3
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh "$COPIA" -m irisauth.data.segcache --config configs/a1.yaml \\
        --entradas iris_crop iris_mask --datasets thousand interval lamp \\
        2>&1 | tee -a results/a1/logs/x03_cache_montagem_$(date +%Y%m%d_%H%M).log
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh "$COPIA" -m irisauth.data.preprocess --config configs/full.yaml \\
        --verify --datasets thousand interval lamp
    # 2. CR4, CR5 e R0 dos três braços (antes do primeiro treino)
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh "$COPIA" -m irisauth.experiments.a1.x03_segmentacao \\
        --config configs/a1.yaml --etapa r0 2>&1 | tee -a results/a1/logs/x03_r0_$(date +%Y%m%d_%H%M).log
    # 3. treino e avaliação de um braço num fold K (GPU; --dry-run antes, lendo "dispositivo: gpu"); na primeira
    #    janela, fold 0 de seg_recorte, de olho_inteiro_geo e de seg_mascara, nessa ordem (seção 9.3)
    B=seg_recorte; K=0
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh "$COPIA" -m irisauth.models.train \\
        --config configs/variants/a1/$B.yaml --fold $K --dry-run
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh "$COPIA" -m irisauth.models.train \\
        --config configs/variants/a1/$B.yaml --fold $K 2>&1 | tee -a results/a1/logs/x03_${B}_treino_$(date +%Y%m%d_%H%M).log
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh "$COPIA" -m irisauth.experiments.e1_run \\
        --config configs/variants/a1/$B.yaml --folds $K --steps embed score_a metrics \\
        2>&1 | tee -a results/a1/logs/x03_${B}_avaliacao_$(date +%Y%m%d_%H%M).log
    #    só se o fold terminar por max_epochs (regra P4, uma vez):
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh "$COPIA" -m irisauth.models.train \\
        --config configs/variants/a1/$B.yaml --fold $K --epochs 150 --extend
    # 4. regra 4.8, depois da avaliação do fold 0 de olho_inteiro_geo
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh "$COPIA" -m irisauth.experiments.a1.x03_segmentacao \\
        --config configs/a1.yaml --etapa controle_c
    # 5. folds 1 a 4 de seg_recorte e de seg_mascara (e de olho_inteiro_geo, se a regra mandar), um fold por vez, com
    #    as mesmas três linhas do passo 3 em cada fold (seção 9.2: --dry-run, treino e e1_run; um log de treino e um
    #    de avaliação). Correção da verificação (agente de IA, 21/11/2026): o laço anterior pulava o --dry-run dos
    #    folds 1 a 4 e juntava treino e avaliação no mesmo log.
    caffeinate -i -m -s nice -n 10 bash -c 'B=$1; for k in 1 2 3 4; do
        # X03, AJUSTE de 21/11/2026 (adendo 7): trava do prazo da seção 4.8, só no braço C, antes do --dry-run e do
        # treino do fold (a pasta é a que o treino de C cria; fold com pasta já existente é retomado). Correção da
        # verificação de método (agente de IA, 21/11/2026): a trava é da extensão inteira (seção 4.8: o prazo já
        # desconta as cerca de 10 h dos quatro folds); só barra se nenhum fold de índice 1 a 4 de C tem pasta.
        if [ "$B" = olho_inteiro_geo ] \\
            && [ -z "$(ls -d artifacts/full/e1_variantes/olho_inteiro_geo/fold[1-4] 2>/dev/null)" ] \\
            && [ "$(date -u +%Y%m%d%H%M)" -ge 202611292300 ]; then
            echo "prazo de lançamento encerrado (29/11/2026, 20h00, UTC-3): extensão do braço C não lançada" \\
                | tee -a results/a1/logs/x03_${B}_treino_$(date +%Y%m%d_%H%M).log; break
        fi
        scripts/run_frozen.sh "$0" -m irisauth.models.train --config configs/variants/a1/$B.yaml --fold $k --dry-run \\
            || break
        scripts/run_frozen.sh "$0" -m irisauth.models.train --config configs/variants/a1/$B.yaml --fold $k 2>&1 \\
            | tee -a results/a1/logs/x03_${B}_treino_$(date +%Y%m%d_%H%M).log; [ "${PIPESTATUS[0]}" -eq 0 ] || break
        scripts/run_frozen.sh "$0" -m irisauth.experiments.e1_run --config configs/variants/a1/$B.yaml --folds $k \\
            --steps embed score_a metrics 2>&1 | tee -a results/a1/logs/x03_${B}_avaliacao_$(date +%Y%m%d_%H%M).log
        [ "${PIPESTATUS[0]}" -eq 0 ] || break
    done' "$COPIA" "$B"
    #    Braço C (B=olho_inteiro_geo), só se a etapa controle_c registrou que a regra 4.8 manda estender: a extensão
    #    só é lançada se a GPU estiver livre para ela até 29/11/2026 às 20h00 (hora de Brasília, 23h00 UTC), com os
    #    passos 5 a 7 da seção 9.3 terminados. X03, AJUSTE de 21/11/2026 (adendo 7), com a correção da verificação de
    #    método (agente de IA, 21/11/2026): a partir desse horário, a trava no início do laço acima (só com
    #    B=olho_inteiro_geo) não lança a extensão se nenhum fold de índice 1 a 4 de C tem pasta, e sai do laço com a
    #    mensagem no log de treino; lançada antes do prazo, a extensão segue nos quatro folds, e um fold já lançado
    #    (pasta existente) é retomado pelo mesmo comando.
    # 6. análise (CPU, 1 processo, sozinha na máquina). X03, AJUSTE de 21/11/2026: se a regra 4.8 mandou estender e a
    #    extensão de C está incompleta, a análise final é recusada antes de 29/11/2026 às 20h00 (23h00 UTC) (seção
    #    7.7); a análise provisória só roda com --analise-provisoria --rascunho <pasta>.
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh "$COPIA" -m irisauth.experiments.a1.x03_segmentacao \\
        --config configs/a1.yaml --etapa analisar 2>&1 | tee -a results/a1/logs/x03_analise_$(date +%Y%m%d_%H%M).log

Rascunho (não é resultado): ``--rascunho <pasta fora de results/ e de artifacts/>``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone  # X03, AJUSTE de 21/11/2026: timezone, para o prazo da seção 7.7
from datetime import timedelta  # X03, AJUSTE de 21/11/2026 (adendo 7, D8): hora de Brasília do prazo no relatório
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.config import cli_errors, load_config, setup_logging
from irisauth.data import layout
from irisauth.data import segcache
from irisauth.experiments import common
from irisauth.experiments.a1 import base

log = logging.getLogger("irisauth.experiments.a1.x03_segmentacao")

BLOCO = "x03_segmentacao"
ESPECIFICACAO = "docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md"
DESCRICAO = "X03: a mesma rede do sistema A sobre a íris localizada pelo open-iris"
ETAPAS = ("r0", "controle_c", "analisar")
ROTULO_PROVISORIA = "ANÁLISE PROVISÓRIA"  # X03, AJUSTE de 21/11/2026: seção 7.7 (--analise-provisoria)
BASES = ("thousand", "interval", "lamp")
NOME_BASE = {"thousand": "Thousand", "interval": "Interval", "lamp": "Lamp"}
PAIRSET_DA_BASE = {"interval": "interval_all", "lamp": "lamp_all"}
#: braço -> variante (arquivo de configs/variants/a1/ ou configs/variants/a1_smoke/)
BRACOS = {"S1": "seg_recorte", "S2": "seg_mascara", "C": "olho_inteiro_geo"}
ENTRADA_DO_BRACO = {"S1": segcache.INPUT_CROP, "S2": segcache.INPUT_MASK, "C": segcache.INPUT_FULL}
SISTEMAS = ("A0", "B", "S1", "S2", "C")
METRICAS = ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "fnmr@fmr=0.0001", "auc")
LEITURAS = ("reject", "omit", "comum")
#: seção 4.7: contrastes, leituras e onde são calculados
CONTRASTES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("S1-A0", "S1", "A0", ("reject", "omit", "comum")),
    ("S2-A0", "S2", "A0", ("reject", "omit", "comum")),
    ("S1-B", "S1", "B", ("reject", "omit", "comum")),
    ("S2-B", "S2", "B", ("reject", "omit", "comum")),
    ("S2-S1", "S2", "S1", ("comum", "reject")),
    ("C-A0", "C", "A0", ("reject", "comum")),
    ("S1-C", "S1", "C", ("comum", "reject")),
    ("S2-C", "S2", "C", ("comum", "reject")),
)
#: X03, AJUSTE de 21/11/2026 (adendo 7, D5): contrastes que envolvem o braço C (sem agregado com um fold só se a
#: extensão de C não foi lançada, seção 7.7)
CONTRASTES_COM_C = tuple(nome for nome, a, b, _ in CONTRASTES if "C" in (a, b))
PALAVRA_DA_ENTRADA = {"S1": "o recorte da íris", "S2": "o recorte mascarado"}
CURTA_DA_ENTRADA = {"S1": "recorte", "S2": "recorte mascarado"}
#: "{o recorte | o recorte mascarado}" das frases de 7.4 ("maior" e "sem diferença demonstrada"), 7.6 e 7.8; só o
#: "menor" de 7.4, item 1, usa "{o recorte da íris | o recorte mascarado}" (PALAVRA_DA_ENTRADA).
ARTIGO_DA_ENTRADA = {"S1": "o recorte", "S2": "o recorte mascarado"}
#: seção 7.1: expressões que o texto deste bloco não usa
PROIBIDAS = (r"não inferior", r"não inferioridade", r"\bH0\b", r"hipótese rejeitada", r"\bconfirma\b",
             r"\bconfirmam\b", r"\brobust[oa]s?\b", r"como esperado", r"\bmelhora\b", r"\bpiora\b", r"pré-registr")
DECLARACOES = (
    "Os hiperparâmetros, o cronograma da margem e as faixas do aumento de dados foram escolhidos e congelados para o "
    "olho inteiro (degrau L0 da seção 6.5 do protocolo). Não foram reajustados para a íris localizada.",
    "O recorte muda a resolução efetiva da íris e normaliza a escala entre sensores.",
    "O segmentador do open-iris foi treinado com subconjuntos do CASIA-IrisV4, entre eles Thousand, Interval e Lamp, "
    "segundo o cartão do modelo, que não diz quais imagens. Os braços S herdam essa dependência; A0 nunca vê "
    "indivíduos de teste.",
    "Há um treino por braço e por fold.",
)
NAO_PERMITE = (
    "Que a segmentação ajuda ou atrapalha o reconhecimento de íris com redes profundas em geral. O resultado vale para "
    "esta CNN, esta receita (fixada para o olho inteiro), este segmentador, estas bases e um treino por braço e por "
    "fold.",
    "Qual dos fatores que mudam entre A0 e S1 (localização, escala, resolução, conjunto de treino, pares de validação) "
    "responde pela diferença. O braço C trata só dos dois últimos, juntos, e só no Fold 1 se a regra não mandar "
    "estender.",
    "Que a escala explica, ou não explica, a queda de A0 fora do sensor de treino. No Interval e no Lamp o recorte "
    "muda localização, escala e resolução de uma vez.",
    "Que o entorno da íris \"carrega identidade\". A diferença entre S2 e S1 mistura a informação do entorno com o "
    "efeito do mascaramento, e o contorno da máscara continua visível.",
    "Qualquer coisa sobre a normalização polar: não há braço polar.",
    "Qualquer coisa sobre as imagens em que o open-iris não chega à geometria. Os braços S não têm embedding nelas; "
    "não se avalia um sistema que recorra ao olho inteiro nesses casos.",
    "Que A0 \"usa\" ou \"não usa\" a íris. S2 mostra o que uma rede treinada só com a íris alcança, não o que A0 faz.",
    "Que a CNN é melhor ou pior que o código de íris como método. A CNN é treinada nesta base, o código não é "
    "treinado, e o segmentador comum viu subconjuntos do CASIA-IrisV4.",
    "Que a geometria está certa. Ninguém abriu imagem; as conferências são numéricas, e uma geometria errada e "
    "plausível passa por elas.",
    "Qualquer coisa sobre latência. Os braços S exigem a segmentação do open-iris antes da CNN, e isso não é medido "
    "aqui.",
    "Generalização a outro sensor ou a outra base: Interval e Lamp são do CASIA-IrisV4 e estão no treino do "
    "segmentador.",
    "Nenhum resultado deste bloco altera a decisão do E1, as duas leituras registradas, a política de NaN, a margem "
    "ou qualquer outra regra das seções 1 a 18 do protocolo. Nada aqui é teste de hipótese.",
    "O tamanho da variação entre treinos. Isso é do bloco X01.",
)
INCERTEZA = (
    "O intervalo mede a incerteza da amostra de indivíduos de teste, condicional aos modelos treinados. Ele não inclui "
    "a variação entre treinos: com um treino por braço e por fold, uma diferença entre dois braços mistura o efeito "
    "da entrada com a variação de um treino para outro. Por isso a leitura exige também o mesmo sinal nos cinco folds.",
    "O intervalo com o fold como unidade (média das cinco diferenças ± 2,776 × desvio padrão / √5) é descritivo, "
    "supõe folds independentes, o que não vale exatamente, e não entra em nenhum rótulo.",
    "A validade do bootstrap percentil para diferenças de EER só foi conferida, neste projeto, para um sistema "
    "(achado COD-8 da revisão).",
    "Com a leitura reject e muitas falhas, FMR e FNMR podem não se cruzar; o valor relatado como EER é então a FNMR "
    "no menor limiar (seção 8.2 do protocolo).",
    "São dezenas de intervalos, sem correção para multiplicidade.",
    "A FNMR em FMR de 0,01% vem de poucos pares de indivíduos com falso aceite (C03).",
)
#: X03, AJUSTE de 21/11/2026 (adendo 7, D7): entra na lista INCERTEZA, depois do item do intervalo t, só quando o
#: relatório tem algum agregado parcial (seção 4.11)
def incerteza_parcial(n_folds: int = 5) -> str:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D13): a frase da D7 com o número de folds do perfil (5 no perfil completo)."""
    return (f"No agregado parcial (k de {int(n_folds)} folds), o intervalo t com o fold como unidade não é calculado, e "
            "a exigência de mesmo sinal vale para os k folds com modelo.")


# X03, AJUSTE de 21/11/2026 (adendo 7, D13): o texto com 5 folds (o do perfil completo), mantido como constante
INCERTEZA_PARCIAL = incerteza_parcial(5)

COLUNAS = {
    "cache_resumo.csv": ["base", "entrada", "n_imagens", "n_com_geometria", "npy_sha256", "opencv_version",
                         "n_decodificacao_diferente", "f_minimo", "f_p0_1", "f_p1", "f_p5", "f_mediana", "f_p95",
                         "f_p99", "f_p99_9", "f_maximo", "diametro_olho_inteiro_p5", "diametro_olho_inteiro_mediana",
                         "diametro_olho_inteiro_p95", "diametro_recorte", "razao_p5", "razao_mediana", "razao_p95"],
    "r0_por_braco.csv": ["braco", "fold", "n_imagens", "n_genuinos", "n_impostores", "r0"],
    "treino_por_braco.csv": ["braco", "fold", "fold_rotulo", "semente_do_fold", "n_imagens_treino", "n_classes",
                             "passos_por_epoca", "epocas", "melhor_epoca", "stop_reason", "extensao_p4", "retomadas",
                             "val_eer", "train_seconds", "fingerprint", "model_sha256", "codigo_id",
                             "g1_loss_no_margin", "g1_train_acc", "g1", "g2_train_acc", "g2", "g3a_train_acc",
                             "g3a", "g3b_menor_val_eer", "g3b_r0", "g3b", "g3c_media_tarde", "g3c_media_cedo",
                             "g3c", "g3"],
    "metricas.csv": ["braco", "base", "conjunto", "fold", "leitura", "metrica", "valor", "n_genuinos",
                     "n_impostores", "n_genuinos_sem_comparacao", "n_impostores_sem_comparacao", "n_imagens",
                     "n_imagens_sem_embedding"],
    "contrastes.csv": ["contraste", "base", "escopo", "leitura", "metrica", "estimativa_primeiro",
                       "estimativa_segundo", "diferenca", "ic_baixo", "ic_alto", "erro_padrao", "n_boot",
                       "n_validas", "semente_bootstrap", "n_genuinos_usados", "n_impostores_usados", "n_folds",
                       "n_folds_abaixo_de_zero", "n_folds_acima_de_zero", "rotulo", "ic_t4_baixo", "ic_t4_alto",
                       "desvio_entre_treinos_x01"],
    "controle_c.csv": ["fold", "d_todos", "ic_baixo", "ic_alto", "d_geo", "ic_baixo_geo", "ic_alto_geo", "limite_pp",
                       "regra_manda_estender", "limite_de_data_e_hora", "gpu_livre_em", "decisao_registrada_em",
                       "extensao_executada"],
    "entre_sensores.csv": ["braco", "fold", "base", "leitura", "eer_thousand", "eer_base", "degradacao_pp"],
    "posicao_entre_a0_e_b.csv": ["braco", "base", "eer_a0", "eer_s", "eer_b", "fracao"],
}
NAN = float("nan")
MENOS = "−"


# =============================================================================
# Formatação
# =============================================================================

def _finito(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _dec(x: Any, casas: int = 2, sinal: bool = False) -> str:
    """Número com vírgula decimal e o sinal de menos tipográfico; ``sinal`` põe "+" nos positivos."""
    if not _finito(x):
        return common.MISSING
    texto = f"{float(x):{'+' if sinal else ''}.{casas}f}".replace(".", ",")
    return texto.replace("-", MENOS)


def _pp(x: Any, casas: int = 2, sinal: bool = False) -> str:
    """Fração em pontos percentuais (100 x)."""
    return _dec(100.0 * float(x), casas, sinal) if _finito(x) else common.MISSING


def _pct(x: Any, casas: int = 2) -> str:
    return _dec(100.0 * float(x), casas) + "%" if _finito(x) else common.MISSING


def _n(x: Any) -> str:
    return f"{int(x):,}".replace(",", ".")


def nome_da_base(nome: str) -> str:
    return NOME_BASE.get(nome, nome)


def conferir_palavras(texto: str) -> None:
    """Seção 7.1: recusa (``ErroExtensao``) um texto com expressão reservada ou proibida."""
    for padrao in PROIBIDAS:
        m = re.search(padrao, texto, flags=re.IGNORECASE)
        if m:
            raise base.ErroExtensao(f"o texto do X03 usa uma expressão vedada pela seção 7.1: {m.group(0)!r}")


# =============================================================================
# Rótulos e regras fixadas (seções 4.8, 4.10 e 7.3)
# =============================================================================

def rotulo_agregado(diferenca: float, ic_baixo: float, ic_alto: float, por_fold: Sequence[float],
                    metrica: str = "eer") -> str:
    """Seção 7.3: "menor", "maior" ou "sem diferença demonstrada" (na AUC, sobre a diferença de 1 − AUC).

    "menor": U < 0 e a diferença é negativa em todos os folds com modelo; "maior": L > 0 e positiva em todos. Uma
    diferença exatamente igual a zero num fold não conta como negativa nem como positiva.
    """
    d, lo, hi = float(diferenca), float(ic_baixo), float(ic_alto)
    folds = [float(v) for v in por_fold]
    if metrica == "auc":
        d, lo, hi, folds = -d, -hi, -lo, [-v for v in folds]
    if not (_finito(lo) and _finito(hi)) or not folds:
        return "sem diferença demonstrada"
    if hi < 0 and all(v < 0 for v in folds):
        return "menor"
    if lo > 0 and all(v > 0 for v in folds):
        return "maior"
    return "sem diferença demonstrada"


def rotulo_do_fold(ic_baixo: float, ic_alto: float, metrica: str = "eer") -> str:
    """Num fold isolado, só o intervalo: "abaixo de zero", "acima de zero" ou "inclui zero" (AUC: sobre 1 − AUC)."""
    lo, hi = float(ic_baixo), float(ic_alto)
    if metrica == "auc":
        lo, hi = -hi, -lo
    if not (_finito(lo) and _finito(hi)):
        return "inclui zero"
    if hi < 0:
        return "abaixo de zero"
    if lo > 0:
        return "acima de zero"
    return "inclui zero"


#: X03, AJUSTE de 22/11/2026 (adendo 11, D23): rótulo do contraste sem par usado (no fold ou no agregado), no lugar de
#: "inclui zero" ou de um dos três rótulos de 7.3
ROTULO_NAO_CALCULADO = "não calculado"
#: X03, AJUSTE de 22/11/2026 (adendo 11, D23): o texto que, nas frases, fica no lugar do número e da conclusão
NAO_CALCULADA = "não pôde ser calculada: não há par em comum entre os dois sistemas nesse conjunto"
#: X03, AJUSTE de 22/11/2026 (adendo 11, D23): campos numéricos do resultado que ficam vazios (NaN) no contraste "não
#: calculado"; ``n_folds_abaixo_de_zero`` e ``n_folds_acima_de_zero`` ficam vazios (None). As contagens que mostram a
#: falta de par (n_genuinos_usados, n_impostores_usados, n_validas), n_boot, a semente, n_folds e o desvio do X01 ficam.
CAMPOS_NUMERICOS_NAO_CALCULADO = ("estimativa_primeiro", "estimativa_segundo", "diferenca", "ic_baixo", "ic_alto",
                                  "erro_padrao", "ic_t4_baixo", "ic_t4_alto")


def sem_par_usado(n_genuinos_usados: Any, n_impostores_usados: Any, n_validas: Any) -> bool:
    """X03, AJUSTE de 22/11/2026 (adendo 11, D23): o contraste não tem par usado (``n_genuinos_usados`` = 0, ou
    ``n_impostores_usados`` = 0, ou ``n_validas`` = 0). Um valor ausente (None) não conta."""
    return any(v is not None and int(v) == 0 for v in (n_genuinos_usados, n_impostores_usados, n_validas))


def _fold_sem_par(res, metrica: str) -> bool:
    """X03, AJUSTE de 22/11/2026 (adendo 11, D23): o resultado de um fold sem par usado na ``metrica`` (sem ``meta``
    ou sem ``n_valid``, o que falta não conta)."""
    meta = getattr(res, "meta", None) or {}
    return sem_par_usado(meta.get("n_genuinos_usados"), meta.get("n_impostores_usados"),
                         getattr(res.diff[metrica], "n_valid", None))


def contraste_nao_calculado(linha: Mapping | None) -> bool:
    """X03, AJUSTE de 22/11/2026 (adendo 11, D23): a linha (agregada ou de fold) tem o rótulo "não calculado"."""
    return bool(linha) and str(linha.get("rotulo") or "") == ROTULO_NAO_CALCULADO


def regra_de_extensao(d_todos: float, d_geo: float, limite: float = 0.003) -> bool:
    """Seção 4.8: estende o braço C se |d_todos| >= 0,30 p.p. ou |d_geo| >= 0,30 p.p. (sem arredondamento)."""
    return bool(abs(float(d_todos)) >= float(limite) or abs(float(d_geo)) >= float(limite))


def intervalo_t4(diferencas: Sequence[float], t: float = 2.776) -> tuple[float, float]:
    """Seção 4.10: média das cinco diferenças ± 2,776 x desvio padrão / √5 (descritivo; só com os cinco folds)."""
    x = np.asarray([float(v) for v in diferencas], dtype=np.float64)
    if x.size != 5 or not np.all(np.isfinite(x)):
        return NAN, NAN
    meia = float(t) * float(x.std(ddof=1)) / math.sqrt(5.0)
    return float(x.mean() - meia), float(x.mean() + meia)


def instante(texto: str) -> datetime:
    """Data e hora ISO com fuso (``2026-11-29T20:00:00-0300``)."""
    return datetime.strptime(str(texto), "%Y-%m-%dT%H:%M:%S%z")


def prazo_por_extenso(texto: Any, entre_parenteses: bool = False) -> str:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D8): o prazo da seção 4.8 por extenso, nas frases do relatório.

    Derivado do valor da chave ``prazo_extensao_c`` (ISO com fuso), lido na hora de Brasília (UTC−3, sem horário de
    verão): ``2026-11-29T20:00:00-0300`` dá "29/11/2026, às 20h00 (hora de Brasília)". Os CSV mantêm o valor ISO.

    X03, AJUSTE de 21/11/2026 (adendo 7, D11): com ``entre_parenteses`` (a data vai dentro de um parêntese da frase),
    "29/11/2026, às 20h00, hora de Brasília", sem o parêntese interno.
    """
    t = instante(texto).astimezone(timezone(timedelta(hours=-3)))
    if entre_parenteses:  # X03, AJUSTE de 21/11/2026 (adendo 7, D11)
        return f"{t:%d/%m/%Y}, às {t:%H}h{t:%M}, hora de Brasília"
    return f"{t:%d/%m/%Y}, às {t:%H}h{t:%M} (hora de Brasília)"


# =============================================================================
# Frases fixadas (seção 7)
# =============================================================================

def segue_sempre_74(a: float) -> str:
    return (f"Entre os dois braços mudam, ao mesmo tempo, a localização, a escala, a resolução efetiva da íris (de "
            f"cerca de {_dec(a, 0)} para 120 pixels de diâmetro), o conjunto de imagens de treino e os pares de "
            "validação que escolhem o modelo; o experimento não separa esses fatores. Os hiperparâmetros foram "
            "escolhidos para o olho inteiro. O segmentador foi treinado com subconjuntos do CASIA-IrisV4. O intervalo "
            "é condicional aos modelos treinados e há um treino por braço e por fold.")


def _folds_do_agregado(n_folds: int | None, cinco: str | None = None, n_perfil: int = 5) -> str:
    """X03, AJUSTE de 21/11/2026 (seção 4.11, agregado parcial): "5 folds" (o texto de 7.4 a 7.6) sem ``n_folds``;
    com o agregado parcial, "{m} folds com modelo". DESVIO DA ESPECIFICAÇÃO: as frases fixadas de 7.4 a 7.6 só dizem
    "nos 5 folds"; no agregado parcial, a contagem é a dos folds com modelo.

    X03, AJUSTE de 21/11/2026 (adendo 7): m = 5 é o agregado completo (o texto fixado, como sem ``n_folds``); com
    m = 1, o singular "1 fold com modelo".

    X03, AJUSTE de 21/11/2026 (adendo 7, D22): ``n_perfil`` é o número de folds do perfil (5 no perfil completo); o
    texto do agregado completo, quando ``cinco`` não é dado, é "{n_perfil} folds" (antes, "5 folds" fixo), e o agregado
    é parcial quando m difere de ``n_perfil``. O texto dado em ``cinco`` (o "cinco folds" de 7.4) não muda."""
    if cinco is None:  # X03, AJUSTE de 21/11/2026 (adendo 7, D22): o número de folds do perfil no lugar do 5 fixo
        cinco = f"{int(n_perfil)} folds"
    if not _parcial(n_folds, n_perfil):  # X03, AJUSTE de 21/11/2026 (adendo 7; D22: n_perfil)
        return cinco
    return "1 fold com modelo" if int(n_folds) == 1 else f"{int(n_folds)} folds com modelo"


def _parcial(n_folds: int | None, n_perfil: int = 5) -> bool:
    """X03, AJUSTE de 21/11/2026 (adendo 7): agregado parcial (seção 4.11) quando há ``n_folds`` e ele não é 5.

    X03, AJUSTE de 21/11/2026 (adendo 7, D22): no lugar do 5 fixo, ``n_perfil``, o número de folds do perfil (5 no
    perfil completo, o padrão)."""
    return n_folds is not None and int(n_folds) != int(n_perfil)  # X03, AJUSTE de 21/11/2026 (adendo 7, D22)


def _nos_folds_do_agregado(n_folds: int | None, cinco: str | None = None, n_perfil: int = 5) -> str:
    """X03, AJUSTE de 21/11/2026 (adendo 7): "nos {...}" de 7.4 a 7.6; com m = 1, "no único fold com modelo".

    X03, AJUSTE de 21/11/2026 (adendo 7, D22): ``n_perfil`` como em :func:`_folds_do_agregado`."""
    if _parcial(n_folds, n_perfil) and int(n_folds) == 1:  # X03, AJUSTE de 21/11/2026 (adendo 7, D22): n_perfil
        return "no único fold com modelo"
    return f"nos {_folds_do_agregado(n_folds, cinco, n_perfil)}"  # X03, AJUSTE de 21/11/2026 (adendo 7, D22)


def _modelos_do_agregado(n_folds: int | None) -> dict[str, str]:
    """X03, AJUSTE de 21/11/2026 (adendo 7): contagem dos modelos da seção 7.8 no agregado parcial (seção 4.11).

    DESVIO DA ESPECIFICAÇÃO: a frase fixada de 7.8 só diz "cinco modelos"; no agregado parcial, a contagem é a dos m
    folds com modelo (um modelo por fold). Sem ``n_folds`` ou com m = 5, o texto fixado; com m = 1, o singular.
    """
    if not _parcial(n_folds):
        return {"nos": "nos cinco modelos", "dos": "dos cinco modelos", "media": "média dos cinco modelos",
                "avaliados": "Os cinco modelos são avaliados nos mesmos pares e não são réplicas independentes."}
    m = int(n_folds)
    if m == 1:
        return {"nos": "no único modelo", "dos": "de 1 modelo", "media": "no único modelo",
                "avaliados": "Há um único modelo, sem réplica."}
    return {"nos": f"nos {m} modelos", "dos": f"dos {m} modelos", "media": f"média dos {m} modelos",
            "avaliados": f"Os {m} modelos são avaliados nos mesmos pares e não são réplicas independentes."}


def frase_74_comum(braco: str, rotulo: str, x: float, y: float, d: float, lo: float, hi: float, k_negativos: int,
                   n_genuinos: int, n_folds: int | None = None, n_perfil: int = 5) -> str:
    """Seção 7.4, item 1 (pares com geometria), uma das três frases pelo rótulo.

    X03, AJUSTE de 21/11/2026: ``n_folds`` é o número de folds com modelo no agregado parcial (seção 4.11); sem ele,
    o texto é o da especificação.
    X03, AJUSTE de 21/11/2026 (adendo 7, D22): ``n_perfil`` é o número de folds do perfil (5 no perfil completo), no
    lugar do 5 fixo de "5 folds" com agregado completo.
    X03, AJUSTE de 22/11/2026 (adendo 11, D23): com o rótulo "não calculado", a diferença "não pôde ser calculada"
    no lugar do número e da conclusão.
    """
    # X03, AJUSTE de 21/11/2026 (adendo 7): "nos {...}" por _nos_folds_do_agregado (singular com m = 1; m = 5 é o
    # agregado completo)
    # X03, AJUSTE de 21/11/2026 (adendo 7, D22): n_perfil passado aos auxiliares (com 5, o texto de antes)
    entrada = PALAVRA_DA_ENTRADA[braco]
    curta = ARTIGO_DA_ENTRADA[braco]
    if rotulo == ROTULO_NAO_CALCULADO:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
        return (f"Nos pares em que o open-iris localiza a íris nas duas imagens, a diferença de EER entre a rede sobre "
                f"{curta} e a de olho inteiro {NAO_CALCULADA}.")
    if rotulo == "menor":
        return (f"Nos pares em que o open-iris localiza a íris nas duas imagens ({_n(n_genuinos)} genuínos "
                f"{_nos_folds_do_agregado(n_folds, 'cinco folds', n_perfil)}), a mesma rede treinada sobre {entrada} "
                f"teve EER de "
                f"{_pct(x)}, contra {_pct(y)} da rede de olho "
                f"inteiro: diferença de {_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p., negativa "
                f"{_nos_folds_do_agregado(n_folds, n_perfil=n_perfil)}. Com esta "
                f"rede e esta receita, nesses pares, a entrada de olho inteiro custou {_pp(-d)} p.p. de EER em relação "
                "à íris localizada.")
    if rotulo == "maior":
        return (f"Nos pares em que o open-iris localiza a íris nas duas imagens, a rede treinada sobre {curta} teve "
                f"EER de {_pct(x)}, contra {_pct(y)} da rede de olho inteiro: diferença de {_pp(d, sinal=True)} "
                f"[{_pp(lo)}; {_pp(hi)}] p.p., positiva {_nos_folds_do_agregado(n_folds, n_perfil=n_perfil)}. Com "
                "esta rede e esta "
                "receita, que foi fixada para o "
                "olho inteiro, localizar a íris não reduziu o erro.")
    return (f"Nos pares em que o open-iris localiza a íris nas duas imagens, a diferença de EER entre a rede sobre "
            f"{curta} e a de olho inteiro foi de {_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p., negativa em "
            f"{k_negativos} de {_folds_do_agregado(n_folds, n_perfil=n_perfil)}. O experimento não demonstrou "
            "diferença. Com um treino "
            "por braço e por fold, ele "
            "não distingue diferenças menores que esse intervalo.")


def frase_74_abaixo_do_limite(d_geo: float) -> str:
    return ("A diferença é menor, em módulo, que o limite de 0,30 p.p. usado no controle do Fold 1; o experimento não a "
            "separa do efeito de treinar e de escolher o modelo sem as imagens sem geometria, que no Fold 1 foi de "
            f"{_pp(d_geo, sinal=True)} p.p.")


# X03, AJUSTE de 21/11/2026 (adendo 7, D19): com o braço C sem modelo no Fold 1 (caso da D12), no lugar da frase
# condicional de 7.4 sobre o limite de 0,30 p.p. (frase_74_abaixo_do_limite), nos mesmos casos em que ela sairia se
# houvesse C (C não estendido aos cinco folds e |D| < 0,30 p.p.).
FRASE_74_SEM_MODELO_C0 = ("Sem modelo do controle C no Fold 1, a diferença não pôde ser comparada com o limite de 0,30 "
                          "p.p., e ela mistura o efeito da entrada com o de tirar imagens do treino.")


def frase_74_reject(braco: str, rotulo: str, x: float, y: float, d: float, lo: float, hi: float, p: float,
                    n_folds: int | None = None, n_perfil: int = 5) -> str:
    """Seção 7.4, item 2 (reject).

    X03, AJUSTE de 21/11/2026 (adendo 7, D14): ``n_folds`` é o número de folds com modelo no agregado parcial; com um
    único fold (k = 1), "Em média," dá lugar a "No único fold com modelo,". Sem ele, o texto é o da especificação.
    X03, AJUSTE de 21/11/2026 (adendo 7, D22): ``n_perfil``, o número de folds do perfil, vai a :func:`_parcial`.
    X03, AJUSTE de 22/11/2026 (adendo 11, D23): com o rótulo "não calculado", a diferença "não pôde ser calculada"
    no lugar dos números e da conclusão (``p`` não entra).
    """
    curta = CURTA_DA_ENTRADA[braco]
    if rotulo == ROTULO_NAO_CALCULADO:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
        return (f"Como sistema de captura única, a diferença de EER entre o braço com {curta} e o olho inteiro "
                f"{NAO_CALCULADA}.")
    # X03, AJUSTE de 21/11/2026 (adendo 7, D14): o início da segunda frase do ramo "maior"
    # X03, AJUSTE de 21/11/2026 (adendo 7, D22): _parcial com o número de folds do perfil
    inicio = "No único fold com modelo," if _parcial(n_folds, n_perfil) and int(n_folds) == 1 else "Em média,"
    if rotulo == "maior":
        return (f"Como sistema de captura única, o braço com {curta} teve EER de {_pct(x)}, contra {_pct(y)} do olho "
                f"inteiro ({_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p.). {inicio} {_dec(100 * p)}% dos genuínos não "
                "têm comparação nesse braço, porque o open-iris não chega à geometria de pelo menos uma das duas "
                "imagens; esse piso era conhecido antes do treino. A rede de olho inteiro produz escore para todos os "
                "pares.")
    return (f"Como sistema de captura única, mesmo contando como erro os {_dec(100 * p)}% de genuínos sem comparação, o "
            f"braço com {curta} teve EER de {_pct(x)}, contra {_pct(y)} do olho inteiro ({_pp(d, sinal=True)} "
            f"[{_pp(lo)}; {_pp(hi)}] p.p.). A vantagem de A0 de produzir escore para toda imagem não compensou a "
            "diferença nos pares com geometria.")


def frase_74_omit(braco: str, x: float, y: float, nao_calculado: bool = False) -> str:
    """Seção 7.4, item 3 (omit).

    X03, AJUSTE de 22/11/2026 (adendo 11, D23): com ``nao_calculado`` (o contraste omit tem o rótulo "não calculado"),
    a diferença "não pôde ser calculada" no lugar dos números e da conclusão.
    """
    if nao_calculado:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
        return (f"Com cada sistema nos pares que ele próprio compara, a diferença de EER entre o braço com "
                f"{CURTA_DA_ENTRADA[braco]} e o olho inteiro {NAO_CALCULADA}.")
    return (f"Cada sistema nos pares que ele próprio compara: {_pct(x)} para o braço com {CURTA_DA_ENTRADA[braco]} "
            f"(pares com geometria) e {_pct(y)} para o olho inteiro (todos os pares). Os dois números não descrevem os "
            "mesmos pares e a diferença não é lida como efeito da entrada.")


def frase_75(rotulo: str, x: float, y: float, d: float, lo: float, hi: float, k_positivos: int,
             n_folds: int | None = None, n_perfil: int = 5) -> str:
    """Seção 7.5 (S2 − S1); ``x`` é a EER de S1 e ``y`` a de S2.

    X03, AJUSTE de 21/11/2026: ``n_folds`` é o número de folds com modelo no agregado parcial (seção 4.11).
    X03, AJUSTE de 21/11/2026 (adendo 7, D22): ``n_perfil`` é o número de folds do perfil (5 no perfil completo).
    X03, AJUSTE de 22/11/2026 (adendo 11, D23): com o rótulo "não calculado", a diferença "não pôde ser calculada"
    no lugar do número e da conclusão; o texto fixo do fim continua.
    """
    # X03, AJUSTE de 21/11/2026 (adendo 7): "nos {...}" por _nos_folds_do_agregado (singular com m = 1) e a vírgula
    # só no agregado parcial (_parcial: m = 5 é o agregado completo)
    # X03, AJUSTE de 21/11/2026 (adendo 7, D22): n_perfil passado aos auxiliares (com 5, o texto de antes)
    if rotulo == ROTULO_NAO_CALCULADO:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
        corpo = f"A diferença de EER entre S2 e S1 (trocar por 255 tudo o que não é íris) {NAO_CALCULADA}."
    elif rotulo == "maior":
        corpo = (f"Com a íris já localizada, trocar por 255 tudo o que não é íris elevou a EER de {_pct(x)} para {_pct(y)} "
                 f"({_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p., positiva "
                 f"{_nos_folds_do_agregado(n_folds, n_perfil=n_perfil)}). Com "
                 "esta receita, a rede "
                 "que vê o entorno imediato da íris errou menos que a rede que vê só os pixels da íris. Um sistema "
                 "descrito como reconhecimento pela íris deveria ser comparado com S2, não com S1.")
    elif rotulo == "menor":
        corpo = (f"Trocar por 255 tudo o que não é íris baixou a EER de {_pct(x)} para {_pct(y)} ({_pp(d, sinal=True)} "
                 f"[{_pp(lo)}; {_pp(hi)}] p.p., negativa {_nos_folds_do_agregado(n_folds, n_perfil=n_perfil)}). Com a "
                 "íris localizada e "
                 "com esta receita, a rede "
                 "que vê só os pixels da íris errou menos que a rede que também vê o entorno imediato.")
    else:
        corpo = (f"Trocar por 255 tudo o que não é íris mudou a EER em {_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p. "
                 f"({k_positivos} de {_folds_do_agregado(n_folds, n_perfil=n_perfil)}"
                 f"{',' if _parcial(n_folds, n_perfil) else ''} com sinal positivo). O experimento não demonstrou que o "
                 "entorno "
                 "imediato "
                 "acrescenta ou tira desempenho quando a íris já está localizada.")
    return corpo + (" O contorno da máscara continua visível em S2, e o recorte de S1 mostra só o entorno imediato da "
                    "íris, não o olho inteiro. O experimento não separa a informação do entorno do efeito do próprio "
                    "mascaramento (borda artificial entre a íris e o fundo em 255, com a receita fixada para o olho "
                    "inteiro), e há um treino por braço e por fold.")


def frase_76(braco: str, rotulo: str, x: float, y: float, d: float, lo: float, hi: float, z: float, f: float,
             n_folds: int | None = None, n_perfil: int = 5) -> str:
    """Seção 7.6, leitura principal (pares que B compara), com o "Segue sempre".

    X03, AJUSTE de 21/11/2026: ``n_folds`` é o número de folds com modelo no agregado parcial (seção 4.11).
    X03, AJUSTE de 21/11/2026 (adendo 7, D22): ``n_perfil`` é o número de folds do perfil (5 no perfil completo).
    X03, AJUSTE de 22/11/2026 (adendo 11, D23): com o rótulo "não calculado", a diferença "não pôde ser calculada"
    no lugar do número e da conclusão ("O experimento não demonstrou diferença..." não sai); o texto fixo do fim
    continua.
    """
    # X03, AJUSTE de 21/11/2026 (adendo 7): "nos {...}" por _nos_folds_do_agregado (singular com m = 1; m = 5 é o
    # agregado completo)
    # X03, AJUSTE de 21/11/2026 (adendo 7, D22): n_perfil passado aos auxiliares (com 5, o texto de antes)
    entrada = ARTIGO_DA_ENTRADA[braco]
    if rotulo == ROTULO_NAO_CALCULADO:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
        corpo = (f"Nos pares que o open-iris compara, a diferença de EER entre a CNN sobre {entrada} e o open-iris "
                 f"{NAO_CALCULADA}.")
    elif rotulo == "maior":
        corpo = (f"Nos pares que o open-iris compara, com a mesma localização da íris, a CNN sobre {entrada} teve EER de "
                 f"{_pct(x)}, contra {_pct(y)} do código de íris do open-iris ({_pp(d, sinal=True)} [{_pp(lo)}; "
                 f"{_pp(hi)}] p.p., positiva {_nos_folds_do_agregado(n_folds, n_perfil=n_perfil)}). A distância entre "
                 f"A0 e B nesses pares "
                 f"({_pp(z)} p.p.) não se "
                 f"explica só pela falta de localização na entrada de A0: localizada a íris, a rede cobriu "
                 f"{_dec(f)} dessa distância.")
    elif rotulo == "menor":
        corpo = (f"Nos pares que o open-iris compara, a CNN sobre {entrada} teve EER de {_pct(x)}, contra {_pct(y)} do "
                 f"open-iris ({_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p., negativa "
                 f"{_nos_folds_do_agregado(n_folds, n_perfil=n_perfil)}).")
    else:
        corpo = (f"Nos pares que o open-iris compara, a diferença de EER entre a CNN sobre {entrada} e o open-iris foi "
                 f"de {_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p. O experimento não demonstrou diferença entre os "
                 "dois com a mesma localização.")
    return corpo + (" Os dois usam o mesmo segmentador, treinado com subconjuntos do CASIA-IrisV4. A CNN foi treinada "
                    "nesta base; o código de íris do open-iris não é treinado.")


def frase_76_reject(p1: float, p2: float, d: float, lo: float, hi: float, nao_calculado: bool = False) -> str:
    """Seção 7.6, leitura reject.

    X03, AJUSTE de 22/11/2026 (adendo 11, D23): com ``nao_calculado`` (o contraste reject tem o rótulo "não
    calculado"), a diferença "não pôde ser calculada" no lugar do número e da conclusão (``p1`` e ``p2``, médias nos
    folds com par usado, não entram).
    """
    if nao_calculado:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
        return f"Como sistemas de captura única, a diferença de EER entre os dois {NAO_CALCULADA}."
    return (f"Como sistemas de captura única, os dois deixam sem comparação quase os mesmos pares ({_dec(100 * p1)}% e "
            f"{_dec(100 * p2)}% dos genuínos); a diferença de EER foi de {_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p.")


def frase_76_lamp(a: int, b: int, c: int) -> str:
    return ("O braço S não aplica os validadores de qualidade do open-iris e por isso deixa menos imagens sem "
            f"comparação ({_n(a)} contra {_n(b)}). Entre as imagens que só o braço S compara estão {_n(c)} em que o "
            "open-iris acusa a geometria de inconsistente.")


def rotulo_entre_parenteses(rotulo: str) -> str:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D10): um rótulo de 7.3 entre parênteses, numa frase.

    Sem agregado parcial, "({rótulo})"; com o sufixo do agregado parcial (seção 4.11), "({rótulo}; agregado parcial, k
    de n folds)", sem parênteses aninhados.
    """
    texto = str(rotulo)
    m = re.fullmatch(r"(.*) \((agregado parcial, \d+ de \d+ folds)\)", texto)
    return f"({m.group(1)}; {m.group(2)})" if m else f"({texto})"


def frase_77(d_todos: float, d_geo: float, estendeu: bool | None, limite_atingido: bool, s1c: Mapping | None = None,
             prazo: str = "", s1_sem_modelo: bool = False) -> str:
    """Seção 7.7. ``estendeu``: a extensão foi executada (``None`` quando a regra não mandou).

    X03, AJUSTE de 21/11/2026 (adendo 7, D10): o rótulo de S1 − C entre parênteses por :func:`rotulo_entre_parenteses`.
    X03, AJUSTE de 21/11/2026 (adendo 7, D11): ``prazo`` vai dentro de um parêntese da frase "por prazo"; quem chama
    passa o prazo por extenso no formato de dentro de parênteses (``prazo_por_extenso(..., entre_parenteses=True)``).
    X03, AJUSTE de 21/11/2026 (adendo 7, D21): ``s1_sem_modelo`` (o braço S1 sem nenhum modelo): com a extensão feita,
    a frase termina com "O contraste S1 − C não pôde ser calculado, porque o braço S1 não produziu modelo." no lugar
    de "O contraste que compara só a entrada é S1 − C: n/d [n/d; n/d] p.p. (sem rótulo)."
    X03, AJUSTE de 22/11/2026 (adendo 11, D23): com o rótulo "não calculado" em ``s1c`` (a extensão feita), a frase
    termina com "O contraste que compara só a entrada é S1 − C, e a diferença não pôde ser calculada: não há par em
    comum entre os dois sistemas nesse conjunto." no lugar do número e do rótulo.
    """
    if not limite_atingido:
        return ("No Fold 1, treinar a rede de olho inteiro só com as imagens que têm geometria mudou a EER em "
                f"{_pp(d_todos, sinal=True)} p.p. em todos os pares e em {_pp(d_geo, sinal=True)} p.p. nos pares com "
                "geometria, abaixo do limite de 0,30 p.p. fixado antes. O controle não foi estendido. Fora do Fold 1, a "
                "diferença entre os braços S e A0 não está separada do efeito de tirar imagens do treino.")
    if estendeu and s1_sem_modelo:  # X03, AJUSTE de 21/11/2026 (adendo 7, D21)
        return ("No Fold 1, treinar a rede de olho inteiro só com as imagens que têm geometria mudou a EER em "
                f"{_pp(d_todos, sinal=True)} p.p. em todos os pares e em {_pp(d_geo, sinal=True)} p.p. nos pares com "
                "geometria. O limite de 0,30 p.p. foi atingido e o controle foi estendido aos cinco folds. O contraste "
                "S1 − C não pôde ser calculado, porque o braço S1 não produziu modelo.")
    if estendeu:
        s1c = s1c or {}
        if contraste_nao_calculado(s1c):  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
            return ("No Fold 1, treinar a rede de olho inteiro só com as imagens que têm geometria mudou a EER em "
                    f"{_pp(d_todos, sinal=True)} p.p. em todos os pares e em {_pp(d_geo, sinal=True)} p.p. nos pares "
                    "com geometria. O limite de 0,30 p.p. foi atingido e o controle foi estendido aos cinco folds. O "
                    f"contraste que compara só a entrada é S1 − C, e a diferença {NAO_CALCULADA}.")
        return ("No Fold 1, treinar a rede de olho inteiro só com as imagens que têm geometria mudou a EER em "
                f"{_pp(d_todos, sinal=True)} p.p. em todos os pares e em {_pp(d_geo, sinal=True)} p.p. nos pares com "
                "geometria. O limite de 0,30 p.p. foi atingido e o controle foi estendido aos cinco folds. O contraste "
                f"que compara só a entrada é S1 − C: {_pp(s1c.get('diferenca'), sinal=True)} [{_pp(s1c.get('ic_baixo'))}; "
                # X03, AJUSTE de 21/11/2026 (adendo 7, D10): rótulo sem parênteses aninhados
                f"{_pp(s1c.get('ic_alto'))}] p.p. {rotulo_entre_parenteses(s1c.get('rotulo', 'sem rótulo'))}.")
    return (f"O limite de 0,30 p.p. foi atingido ({_pp(d_todos, sinal=True)} e {_pp(d_geo, sinal=True)} p.p.). A regra "
            "mandou estender; a extensão não foi executada por prazo (a GPU não ficou livre para ela até a data e a "
            f"hora fixadas antes, {prazo}). Fora do Fold 1, o contraste S1 − A0 mistura o efeito da entrada com o de "
            f"tirar imagens do treino, e a diferença medida no Fold 1 para esse segundo efeito foi de "
            f"{_pp(d_geo, sinal=True)} p.p.")


# X03, AJUSTE de 21/11/2026 (adendo 7, D12): seção 7.7 quando o braço C não produziu modelo no Fold 1 (fold de índice
# 0); a regra 4.8 não se aplica e nenhum contraste com C é calculado.
FRASE_77_SEM_MODELO_C0 = ("O controle C não produziu modelo no Fold 1. A regra 4.8 não pôde ser aplicada, e fora do Fold 1 "
                          "a diferença entre os braços S e A0 não está separada do efeito de tirar imagens do treino.")


def frase_77_s1c_fold1(d: float, lo: float, hi: float) -> str:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D20): seção 7.7, último item ("Em qualquer caso, o contraste S1-C do Fold 1
    é relatado com o intervalo desse fold e sem rótulo agregado"), sempre que o braço C tem modelo no Fold 1; na
    leitura da frase de extensão de 7.7 (pares em comum)."""
    return (f"No Fold 1, S1 − C: {_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p. (intervalo desse fold, sem rótulo "
            "agregado).")


# X03, AJUSTE de 21/11/2026 (adendo 7, D20): o mesmo item, quando o braço S1 não tem modelo no Fold 1
FRASE_77_S1C_FOLD1_SEM_S1 = ("No Fold 1, o contraste S1 − C não pôde ser calculado, porque o braço S1 não produziu modelo "
                             "nesse fold.")
# X03, AJUSTE de 22/11/2026 (adendo 11, D23): o mesmo item, com modelo de S1 e de C no Fold 1 e o contraste S1 − C desse
# fold sem par usado (rótulo "não calculado")
FRASE_77_S1C_FOLD1_NAO_CALCULADO = f"No Fold 1, a diferença S1 − C {NAO_CALCULADA}."


def frase_77_provisoria(d_todos: float, d_geo: float, prazo: str) -> str:
    """X03, AJUSTE de 21/11/2026: seção 7.7 numa análise provisória (``--analise-provisoria``), antes do prazo de 4.8.

    DESVIO DA ESPECIFICAÇÃO: a especificação não fixa frase para este caso; esta substitui a frase "a extensão não foi
    executada por prazo", que antes do prazo não descreve o que aconteceu.
    """
    return (f"O limite de 0,30 p.p. foi atingido ({_pp(d_todos, sinal=True)} e {_pp(d_geo, sinal=True)} p.p.). A regra "
            "mandou estender. Nesta análise provisória, os folds de índice 1 a 4 de C não estão todos treinados; a "
            f"data e a hora fixadas antes para lançar a extensão são {prazo}.")


def agora_utc() -> datetime:
    """X03, AJUSTE de 21/11/2026: relógio da conferência do prazo de 4.8 (substituível nos testes)."""
    return datetime.now(timezone.utc)


def conferir_prazo_da_extensao(ex: base.Execucao, manda: bool | None, folds_c: Sequence[int],
                               provisoria: bool, lancados_c: Sequence[int] = ()) -> bool:
    """X03, AJUSTE de 21/11/2026: seção 7.7. Devolve se a análise é provisória; recusa a análise final antes da hora.

    A frase "a extensão não foi executada por prazo" só é verdadeira se a regra 4.8 mandou estender, nenhum dos folds
    de índice 1 a 4 de C tem modelo e o prazo fixado (``prazo_extensao_c``, 29/11/2026 às 20h00 em UTC−3, isto é,
    23h00 UTC) já passou. Com a regra mandando estender e a extensão incompleta, a análise final é recusada antes do
    prazo, e também depois dele se algum desses folds já tem modelo (extensão lançada e ainda não terminada). Com
    ``provisoria`` (opção ``--analise-provisoria``, só em rascunho), a análise roda e todo o relatório leva a marca de
    análise provisória; a opção é recusada quando a análise pode ser a final.

    Correção da verificação (agente de IA, 21/11/2026): ``lancados_c`` são os folds de C cujo treino foi lançado
    (``train.log`` na pasta do fold), com ou sem modelo. Um fold lançado e ainda sem modelo também conta como extensão
    lançada; sem isso, depois do prazo, a frase "a extensão não foi executada por prazo" sairia falsa.
    """
    extensao = [k for k in layout.folds(ex.cfg) if k != 0]
    feitos = sorted(set(int(k) for k in folds_c) & set(extensao))
    lancados = sorted((set(int(k) for k in lancados_c) & set(extensao)) - set(feitos))
    incompleta = bool(manda) and len(feitos) < len(extensao)
    prazo = str(ex.parametros["prazo_extensao_c"])
    antes_do_prazo = agora_utc() < instante(prazo)
    if incompleta and (antes_do_prazo or feitos or lancados):
        if provisoria:
            return True
        raise base.ErroExtensao(
            "a regra 4.8 mandou estender o braço C e os folds de índice 1 a 4 de C não estão todos treinados "
            f"(com modelo: {feitos or 'nenhum'}; lançados sem modelo: {lancados or 'nenhum'}); "
            # X03, AJUSTE de 21/11/2026 (adendo 7, D11): o prazo por extenso, dentro do parêntese (antes, o valor ISO)
            + (f"o prazo fixado para lançar a extensão ({prazo_por_extenso(prazo, entre_parenteses=True)}; "
               f"{instante(prazo).astimezone(timezone.utc):%d/%m/%Y %H:%M} UTC) ainda não passou"
               if antes_do_prazo else "a extensão foi lançada e não terminou (se um fold de C ficou sem modelo pela "
                                      "seção 4.11, o caso exige adendo)")
            + ". A análise final não roda agora, porque a frase da seção 7.7 \"a extensão não foi executada por prazo\" "
            "não seria verdadeira. Rode depois do prazo, ou depois da extensão, ou use --analise-provisoria com "
            "--rascunho <pasta>.")
    if provisoria:
        raise base.ErroExtensao("--analise-provisoria só vale quando a regra 4.8 mandou estender, a extensão do braço C "
                                "está incompleta e a análise final ainda não pode rodar; aqui a análise pode ser a final")
    return False


def frase_78(braco: str, base_nome: str, rotulo: str, x: float, y: float, d: float, lo: float, hi: float,
             k_negativos: int, q_s: float, q_a0: float, r: float, d2: float, lo2: float, hi2: float,
             n_folds: int | None = None, nao_calculado_b: bool = False) -> str:
    """Seção 7.8 (Interval e Lamp, pares com geometria, média dos cinco modelos), com o "Segue sempre".

    X03, AJUSTE de 21/11/2026 (adendo 7): ``n_folds`` é o número de folds com modelo no agregado parcial (seção 4.11),
    como em 7.4 a 7.6 (ajuste D2); sem ele ou com 5, o texto é o da especificação (:func:`_modelos_do_agregado`).
    X03, AJUSTE de 22/11/2026 (adendo 11, D23): com o rótulo "não calculado" (contraste com A0), a diferença "não pôde
    ser calculada" no lugar do número e da conclusão; com ``nao_calculado_b`` (o contraste com o open-iris na mesma
    base tem o rótulo "não calculado"), "A diferença para o open-iris nos pares que ele compara não pôde ser
    calculada: ..." no lugar de "... é de {d2} [{lo2}; {hi2}] p.p.". O resto da frase não muda.
    """
    c = _modelos_do_agregado(n_folds)  # X03, AJUSTE de 21/11/2026 (adendo 7)
    entrada = ARTIGO_DA_ENTRADA[braco]
    b = nome_da_base(base_nome)
    # X03, AJUSTE de 22/11/2026 (adendo 11, D23): a frase da diferença para o open-iris (com o número ou sem ele)
    dif_b = (f"A diferença para o open-iris nos pares que ele compara {NAO_CALCULADA}." if nao_calculado_b else
             f"A diferença para o open-iris nos pares que ele compara é de {_pp(d2, sinal=True)} [{_pp(lo2)}; "
             f"{_pp(hi2)}] p.p.")
    if rotulo == ROTULO_NAO_CALCULADO:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
        corpo = f"No {b}, a diferença de EER entre a rede sobre {entrada} e a rede de olho inteiro {NAO_CALCULADA}."
    elif rotulo == "menor":
        corpo = (f"No {b}, sem re-treino, a EER da rede sobre {entrada} foi de {_pct(x)}, contra {_pct(y)} da rede de "
                 f"olho inteiro ({_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p., negativa {c['nos']}). Com a "
                 f"entrada localizada, a rede errou menos no {b}.")
    elif rotulo == "maior":
        corpo = (f"No {b}, a rede sobre {entrada} teve EER de {_pct(x)}, contra {_pct(y)} da rede de olho inteiro "
                 f"({_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p., positiva {c['nos']}). A entrada localizada "
                 f"não reduziu o erro no {b}.")
    else:
        corpo = (f"No {b}, a diferença foi de {_pp(d, sinal=True)} [{_pp(lo)}; {_pp(hi)}] p.p., negativa em "
                 f"{k_negativos} {c['dos']}. O experimento não demonstrou que a entrada localizada muda o erro "
                 f"no {b}.")
    return corpo + (f" A queda em relação ao teste do Thousand, nos pares com geometria, foi de {_pp(q_s, sinal=True)} "
                    f"p.p. no braço e de {_pp(q_a0, sinal=True)} p.p. na rede de olho inteiro ({c['media']}, "
                    # X03, AJUSTE de 22/11/2026 (adendo 11, D23): dif_b no lugar do texto com d2, lo2 e hi2
                    f"sem intervalo); a EER do braço no {b} é {_dec(r)} vezes a dele no Thousand. {dif_b} O "
                    "recorte muda ao mesmo tempo a localização, a escala e a resolução da íris, e o experimento não diz "
                    f"qual delas responde pela diferença. O {b} é um subconjunto do CASIA-IrisV4 e está entre os dados "
                    f"de treino do segmentador. {c['avaliados']}")


def frase_79_atendeu(braco: str, r0: float) -> str:
    return (f"No Fold 1, o braço {braco} atendeu aos critérios G1, G2 e G3 da seção 6.5 do protocolo, lidos com o R0 do "
            f"próprio braço ({_dec(r0, 4)}).")


def frase_79_nao_atendeu(braco: str, criterio: str, valor: str, limiar: str) -> str:
    entrada = {"S1": "recorte", "S2": "recorte mascarado"}.get(braco, "olho inteiro com treino restrito")
    return (f"No Fold 1, o braço {braco} não atendeu ao critério {criterio} com a receita fixada para o olho inteiro "
            f"({valor} contra {limiar}). A receita não foi reajustada. Os números do braço descrevem um treino que não "
            f"convergiu pelos critérios registrados e não medem o que a entrada {entrada} permitiria com outra receita.")


FECHO_79 = ("o braço não convergiu pelos critérios registrados, e este resultado não é lido como favorável à alegação "
            "de que dispensar a localização não custa desempenho")


def _folds_sem_modelo(ex: base.Execucao, braco: str, folds_braco: set[int], lancados_c: Sequence[int]) -> list[int]:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D6): folds que recebem a frase de 7.9 de fold sem modelo.

    S1 e S2: todo fold sem modelo, como antes. C: só os folds de índice 1 a 4 lançados (``train.log`` na pasta do
    fold, ``lancados_c``) e sem modelo; fold de C não lançado não é fold sem modelo (antes, a frase nunca saía para C).

    X03, AJUSTE de 21/11/2026 (adendo 7, D12): o fold de índice 0 de C sem modelo também recebe a frase (seção 4.11:
    todo fold sem modelo é relatado; o fold de índice 0 de C é sempre lançado, seção 9.3).
    """
    if braco == "C":
        lancados = {int(k) for k in lancados_c}
        return [k for k in layout.folds(ex.cfg) if (k == 0 or k in lancados)  # X03, AJUSTE de 21/11/2026 (adendo 7, D12)
                and k not in folds_braco]
    return [k for k in layout.folds(ex.cfg) if k not in folds_braco]


def frase_79_sem_modelo(braco: str, fold: int, motivo: str, m: int, n: int = 5) -> str:
    """Seção 7.9, fold sem modelo.

    X03, AJUSTE de 21/11/2026 (adendo 7, D13): ``n`` é o número de folds do perfil (5 no perfil completo), não um 5
    fixo; com m = 0, a segunda oração é "O braço {b} não tem agregado."
    """
    if int(m) == 0:  # X03, AJUSTE de 21/11/2026 (adendo 7, D13)
        return (f"O braço {braco} não produziu modelo no {base.rotulo_fold(fold)} ({motivo}). O braço {braco} não tem "
                "agregado.")
    return (f"O braço {braco} não produziu modelo no {base.rotulo_fold(fold)} ({motivo}). O agregado do braço usa {m} de "
            f"{int(n)} folds.")  # X03, AJUSTE de 21/11/2026 (adendo 7, D13): n no lugar do 5 fixo


def frase_79_nao_lido(braco: str, criterio: str, motivo: str) -> str:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D15): no Fold 1, um critério não lido (no lugar de "atendeu aos critérios")."""
    return f"No Fold 1, o critério {criterio} do braço {braco} não foi lido ({motivo})."


def criterio_nao_lido(t: Mapping[str, Any]) -> tuple[str, str] | None:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D15): ``(critério, motivo)`` quando, sem nenhuma falha, um único critério
    não foi lido e os demais passam (hoje, só G3 (b) com R0 ausente ou não finito); senão ``None``.

    Com o histórico curto, vários critérios ficam "não lido (n épocas)" de uma vez, e a frase continua a de antes ("os
    critérios do braço não puderam ser lidos").

    X03, AJUSTE de 21/11/2026 (adendo 7, D18): o histórico curto passou a ser tratado por :func:`criterios_nao_lidos`
    (esta função não muda).
    """
    valores = [(nome, str(t.get(chave) or "")) for nome, chave in CRITERIOS_7_9]
    if any(v == "FALHA" for _, v in valores):
        return None
    nao_lidos = [(nome, v) for nome, v in valores if v.startswith("não lido")]
    if len(nao_lidos) != 1 or any(v != "passa" for nome, v in valores if (nome, v) not in nao_lidos):
        return None
    nome, v = nao_lidos[0]
    m = re.fullmatch(r"não lido \((.*)\)", v)
    return nome, (m.group(1) if m else v)


def criterios_nao_lidos(t: Mapping[str, Any]) -> tuple[list[str], str] | None:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D18): ``([critérios], motivo)`` quando, sem nenhuma falha, pelo menos um
    critério não foi lido e os demais passam; senão ``None``.

    Os critérios são os da tabela P2 (G1, G2 e G3); G3 com as três partes (a), (b) e (c) não lidas conta como um
    critério só, "G3" (com o histórico curto, as três ficam "não lido (n épocas)" juntas); uma parte de G3 não lida
    sozinha mantém o nome da parte ("G3 (b)", como na D15). O motivo é o texto do módulo sem o parêntese aninhado
    ("não lido (15 épocas)" dá "15 épocas"); motivos diferentes, se houver, vão juntos, separados por "; ".
    """
    valores = [(nome, str(t.get(chave) or "")) for nome, chave in CRITERIOS_7_9]
    if any(v == "FALHA" for _, v in valores):
        return None
    nao_lidos = [(nome, v) for nome, v in valores if v.startswith("não lido")]
    if not nao_lidos or any(v != "passa" for _, v in valores if not v.startswith("não lido")):
        return None
    partes_g3 = [nome for nome, _ in nao_lidos if nome.startswith("G3")]
    nomes = [nome for nome, _ in nao_lidos if not nome.startswith("G3")]
    nomes += ["G3"] if len(partes_g3) == 3 else partes_g3
    motivos: list[str] = []
    for _, v in nao_lidos:
        m = re.fullmatch(r"não lido \((.*)\)", v)
        motivo = m.group(1) if m else v
        if motivo not in motivos:
            motivos.append(motivo)
    return nomes, "; ".join(motivos)


def lista_de_criterios(nomes: Sequence[str]) -> str:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D18): "G1, G2 e G3", "G2 e G3" (um nome só: o próprio nome)."""
    nomes = [str(n) for n in nomes]
    return nomes[0] if len(nomes) == 1 else ", ".join(nomes[:-1]) + " e " + nomes[-1]


def frase_79_nao_lidos(braco: str, criterios: Sequence[str], motivo: str) -> str:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D18): no Fold 1, mais de um critério não lido no mesmo braço (uma frase só)."""
    return f"No Fold 1, os critérios {lista_de_criterios(criterios)} do braço {braco} não foram lidos ({motivo})."


#: X03, AJUSTE de 21/11/2026 (adendo 7, D15): critérios da tabela P2 lidos no Fold 1 (nome na frase, coluna do CSV)
CRITERIOS_7_9 = (("G1", "g1"), ("G2", "g2"), ("G3 (a)", "g3a"), ("G3 (b)", "g3b"), ("G3 (c)", "g3c"))
#: X03, AJUSTE de 21/11/2026 (adendo 7, D15): motivo de G3 (b) não lido (``g3b`` = "não lido (<motivo>)")
MOTIVO_R0_NAO_LIDO = "R0 do braço ausente ou não finito"


def frase_72_decodificacao(n: int, k: int) -> str:
    """Seção 7.2, item 6 (relatada no X03, com o cache segmentado)."""
    if k == 0:
        return ("Os pixels decodificados pelo OpenCV 4.7.0 do ambiente do open-iris e pelo OpenCV 5.0.0 do ambiente "
                f"principal são idênticos nas {_n(n)} imagens com geometria.")
    return (f"Em {_n(k)} de {_n(n)} imagens com geometria, os pixels decodificados nos dois ambientes diferem. Nessas "
            "imagens a geometria foi estimada sobre pixels diferentes dos que alimentam a rede; o tamanho da diferença "
            "não foi medido e nada foi corrigido.")


def ordenar_frases_com_convergencia(frase_resultado: str, rotulo: str, frase_nao_convergiu: str | None) -> list[str]:
    """Seção 7.9: ordem e fecho das frases quando o braço não atendeu a um critério no Fold 1.

    Rótulo "menor" (o braço erra menos): a frase adversa vem como está, seguida da frase de não convergência. Rótulo
    "maior" ou "sem diferença demonstrada": a frase de não convergência vem antes, e a do resultado termina com o
    fecho fixado. Sem falha de convergência, só a frase do resultado.
    """
    if frase_nao_convergiu is None:
        return [frase_resultado]
    if rotulo == "menor":
        return [frase_resultado, frase_nao_convergiu]
    return [frase_nao_convergiu, frase_resultado.rstrip(".") + "; " + FECHO_79 + "."]


# =============================================================================
# Parâmetros, travas e máquina
# =============================================================================

def parametros(cfg) -> dict:
    return base.carregar_parametros(cfg, BLOCO)


def parametros_do_recorte(cfg) -> segcache.CropParams:
    """Parâmetros do recorte da seção ``x03_segmentacao.recorte`` (os padrões da especificação sem o arquivo)."""
    try:
        p = parametros(cfg)
    except base.ErroExtensao:
        return segcache.DEFAULT_PARAMS
    return segcache.crop_params_from(p.get("recorte"))


def conferir_travas_x03(cfg) -> str:
    """As três travas da seção 1 (campo vazio, hash diferente, linha ausente na seção 7 do plano)."""
    from irisauth.experiments.a1 import x02_geometria

    return x02_geometria.conferir_travas(cfg, parametros(cfg))


def conferir_maquina(cfg, recusar: bool) -> dict[str, Any]:
    """Seção 9.2: tomada, troca, carga e trava do treino; recusa a partida fora das condições se ``recusar``."""
    from irisauth.experiments.a1 import x02_geometria

    p = parametros(cfg).get("maquina") or {"carga_maxima_1min": 3.0, "troca_maxima_mb": 1024, "exige_tomada": True}
    cond = x02_geometria.condicoes_da_maquina()
    problemas = x02_geometria.problemas_da_maquina(cond, p)
    trava = x02_geometria.trava_do_treino(cfg)
    if trava.get("tomada"):
        problemas.append(f"a trava do treino está tomada ({trava['caminho']}; {trava.get('dono') or 'dono não informado'})")
    if problemas and recusar:
        raise base.ErroExtensao("condições da máquina fora da seção 9.2: " + "; ".join(problemas))
    return {"condicoes": cond, "trava_do_treino": trava, "problemas": problemas, "recusou": bool(problemas and recusar)}


def cfg_do_braco(cfg, braco: str):
    """Configuração da variante do braço sobre o perfil ``cfg`` (``configs/variants/<perfil>/<variante>.yaml``)."""
    from irisauth.models.variants import load_variant_config

    return load_variant_config(cfg.config_path, BRACOS[braco])


class ExecucaoX03(base.Execucao):
    """``Execucao`` de uma etapa do bloco.

    DESVIO DA ESPECIFICAÇÃO: a seção 6.4 lista um único ``PROCEDENCIA.json`` em ``results/a1/x03_segmentacao/``; com
    três etapas, cada uma sobrescreveria a anterior. Como no X02 (adendo 2, X02, item 1), a procedência da etapa
    ``analisar`` é a da seção 6.4, e as das etapas ``r0`` e ``controle_c`` ficam em ``etapas/<etapa>/PROCEDENCIA.json``.
    Nenhum número muda.
    """

    def __init__(self, cfg, parametros_: Mapping[str, Any], rascunho: Path | None, etapa: str) -> None:
        if etapa not in ETAPAS:
            raise base.ErroExtensao(f"etapa desconhecida: {etapa!r} (opções: {', '.join(ETAPAS)})")
        super().__init__(cfg, BLOCO, parametros=parametros_, rascunho=rascunho,
                         dir_artefatos=Path(cfg.paths.artifacts) / "a1" / BLOCO)
        self.etapa = etapa
        self.provisoria = False  # X03, AJUSTE de 21/11/2026: análise provisória da seção 7.7 (só em rascunho)

    @property
    def rotulo(self) -> str:
        """X03, AJUSTE de 21/11/2026: na análise provisória, o rótulo de toda saída leva "ANÁLISE PROVISÓRIA"."""
        rotulo = super().rotulo
        return f"{rotulo}; {ROTULO_PROVISORIA}" if getattr(self, "provisoria", False) else rotulo

    def _gravar_procedencia(self, concluida: bool, resumo: Any = None) -> Path:
        if self.etapa == "analisar":
            return super()._gravar_procedencia(concluida, resumo)
        principal = self.dir_saida
        self.dir_saida = principal / "etapas" / self.etapa
        self.dir_saida.mkdir(parents=True, exist_ok=True)
        try:
            return super()._gravar_procedencia(concluida, resumo)
        finally:
            self.dir_saida = principal

    def tabela(self, nome: str, linhas: Sequence[Mapping[str, Any]]) -> Path:
        """CSV com as colunas da seção 6.4 e, por último, a coluna ``rotulo_extensao`` com "EXTENSÃO, post hoc".

        DESVIO DA ESPECIFICAÇÃO: a regra do rótulo (seção 1) pede "EXTENSÃO, post hoc" em toda tabela; como
        ``contrastes.csv`` já tem a coluna ``rotulo`` (seção 7.3), a coluna do rótulo da extensão se chama
        ``rotulo_extensao`` em todas as tabelas do X03.
        """
        colunas = COLUNAS[nome]
        return self.csv(nome, [{**{c: linha.get(c) for c in colunas}, "rotulo_extensao": self.rotulo}
                               for linha in linhas], [*colunas, "rotulo_extensao"])


# =============================================================================
# Controles CR0 e CR6 a CR11
# =============================================================================

def _ler_lista_sha256(caminho: Path) -> list[tuple[str, str]]:
    saida = []
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        partes = linha.split(None, 1)
        saida.append((partes[0].lower(), partes[1].strip().lstrip("*")))
    return saida


def controle_cr0(ex: base.Execucao, momento: str) -> dict[str, Any]:
    """CR0: as três listas de SHA-256 registradas conferem e ``results/full`` registrado não tem mudança no Git.

    Só no perfil completo (``nao_se_aplica`` na fumaça). Os arquivos das listas não são registrados como entrada
    (são centenas); o resultado vai para a procedência.
    """
    cfg = ex.cfg
    if not ex.perfil["is_result"]:
        ex.nao_se_aplica(f"CR0 ({momento})", "perfil sem dados reais: as listas registradas são do perfil completo")
        return {}
    raiz = Path(cfg.project_root)
    p = ex.parametros.get("cr0") or {}
    resumo: dict[str, Any] = {}
    for rel, esperado in (p.get("listas") or {}).items():
        lista = ex.entrada(raiz / rel)
        itens = _ler_lista_sha256(lista)
        ruins = [nome for sha, nome in itens if not (raiz / nome).is_file() or base.sha256_arquivo(raiz / nome) != sha]
        ex.controle(f"CR0 ({momento}): {rel}, arquivos na lista", len(itens), int(esperado), fonte=ESPECIFICACAO)
        ex.controle(f"CR0 ({momento}): {rel}, arquivos que não conferem", len(ruins), 0, fonte=ESPECIFICACAO)
        resumo[rel] = {"n": len(itens), "divergentes": ruins[:20]}
    pastas = [str(v) for v in p.get("git_status") or []]
    if pastas:
        try:
            saida = subprocess.run(["git", "status", "--porcelain", "--", *pastas], cwd=str(raiz), capture_output=True,
                                   text=True, timeout=120, check=False).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            saida = f"git indisponível: {exc}"
        ex.controle(f"CR0 ({momento}): git status --porcelain de results/full registrado", saida.strip(), "",
                    fonte=ESPECIFICACAO)
        resumo["git_status"] = saida.strip()
    return resumo


def controle_cr6(ex: base.Execucao) -> None:
    """CR6: configuração do E1 e sementes da seção 4.9."""
    cfg, p = ex.cfg, ex.parametros
    if not ex.perfil["is_result"]:
        ex.nao_se_aplica("CR6", "perfil de fumaça: as sementes e a configuração conferidas são as do perfil completo")
        return
    e1 = common.e1_settings(cfg)
    esperado = p["cr6"]
    from irisauth.metrics.bootstrap import fold_bootstrap_seeds, repetition_seeds

    ex.controle("CR6: métricas do bloco", list(METRICAS), [str(m) for m in p["metricas"]])
    ex.controle("CR6: e1.n_boot", int(e1["n_boot"]), int(esperado["n_boot"]))
    ex.controle("CR6: e1.ci_level", float(e1["ci_level"]), float(esperado["ci_level"]))
    ex.controle("CR6: e1.bootstrap_seed", int(e1["bootstrap_seed"]), int(esperado["bootstrap_seed"]))
    ex.controle("CR6: e1.nan_policy", str(e1["nan_policy"]), str(esperado["nan_policy"]))
    ex.controle("CR6: protocol.fold_seeds", [int(s) for s in cfg.protocol.fold_seeds], [int(s) for s in esperado["fold_seeds"]])
    ex.controle("CR6: sementes do bootstrap por fold", fold_bootstrap_seeds(int(e1["bootstrap_seed"]), 5),
                [int(s) for s in esperado["fold_bootstrap_seeds"]])
    sementes = repetition_seeds(int(e1["bootstrap_seed"]), 8)
    ex.controle("CR6: sementes conjuntas do Interval e do Lamp", [sementes[6], sementes[7]],
                [int(esperado["semente_conjunta"]["interval"]), int(esperado["semente_conjunta"]["lamp"])])


def _num(texto: Any) -> float:
    return base.numero(texto)


def controle_cr7_cr8(ex: base.Execucao, metricas_pontuais: Mapping, esperado: Mapping) -> None:
    """CR7 e CR8: EER de A0 e de B por fold (e por modelo no Interval e no Lamp), igualdade exata com o publicado.

    ``metricas_pontuais[(sistema, base, fold, leitura)]`` é o dicionário de métricas pontuais (``eer``) e
    ``n_genuinos_sem_comparacao``; ``esperado`` é a seção ``cr7_cr8`` dos parâmetros.
    """
    for base_nome, valores in (esperado.get("eer_a0") or {}).items():
        for fold, valor in enumerate(valores):
            chave = ("A0", base_nome, fold, "reject")
            if chave not in metricas_pontuais:
                continue
            ex.controle(f"CR7: EER de A0, {base_nome}, fold {fold}", metricas_pontuais[chave]["eer"], float(valor),
                        fonte="results/full/e1/csv/metricas_por_fold.csv")
    for leitura, por_base in (esperado.get("eer_b") or {}).items():
        for base_nome, valores in por_base.items():
            for fold, valor in enumerate(valores if isinstance(valores, list) else [valores] * 5):
                chave = ("B", base_nome, fold, leitura)
                if chave not in metricas_pontuais:
                    continue
                ex.controle(f"CR8: EER de B ({leitura}), {base_nome}, fold {fold}", metricas_pontuais[chave]["eer"],
                            float(valor), fonte="results/full/e1/csv/metricas_por_fold.csv")
    for fold, valor in enumerate(esperado.get("genuinos_sem_comparacao_b") or []):
        chave = ("B", "thousand", fold, "reject")
        if chave in metricas_pontuais:
            ex.controle(f"CR8: genuínos sem comparação de B, fold {fold}",
                        int(metricas_pontuais[chave]["n_genuinos_sem_comparacao"]), int(valor),
                        fonte="results/full/e1/csv/metricas_por_fold.csv")


def controle_cr9(ex: base.Execucao, a0_menos_b: Mapping[str, Any], publicados: Mapping[str, Any]) -> None:
    """CR9: A0 − B com as réplicas registradas, igualdade exata (frações) com ``csv/bootstrap.csv``.

    ``a0_menos_b[(base, escopo, leitura)]`` é um :class:`~irisauth.metrics.bootstrap.Estimate` da diferença de EER;
    ``publicados`` tem as mesmas chaves e ``(estimativa, ic_baixo, ic_alto)``.
    """
    for chave, (est, lo, hi) in publicados.items():
        if chave not in a0_menos_b:
            continue
        obtido = a0_menos_b[chave]
        nome = f"CR9: A0 − B, {chave[0]}, {chave[1]}, {chave[2]}"
        ex.controle(f"{nome}, diferença", obtido.estimate, float(est), fonte="results/full/e1/csv/bootstrap.csv")
        ex.controle(f"{nome}, IC baixo", obtido.ci_low, float(lo), fonte="results/full/e1/csv/bootstrap.csv")
        ex.controle(f"{nome}, IC alto", obtido.ci_high, float(hi), fonte="results/full/e1/csv/bootstrap.csv")


def publicados_cr9(ex: base.Execucao) -> dict[tuple[str, str, str], tuple[float, float, float]]:
    """Os números de ``results/full/e1/csv/bootstrap.csv`` que o CR9 confere (diferença de EER, grupo ``diff``)."""
    if not ex.perfil["is_result"]:
        return {}
    caminho = Path(ex.cfg.project_root) / "results" / "full" / "e1" / "csv" / "bootstrap.csv"
    saida = {}
    mapa = {"independent": "reject", "common": "comum", "joint": "reject"}
    for l in ex.csv_entrada(caminho):
        if l["group"] != "diff" or l["metric"] != "eer" or l["analysis"] not in mapa:
            continue
        if l["dataset"] == "thousand" and l["analysis"] == "joint":
            continue
        if l["dataset"] != "thousand" and l["analysis"] != "joint":
            continue
        escopo = "agregado" if l["scope"] == "aggregate" else l["scope"]
        if l["dataset"] != "thousand":
            escopo = "media_dos_modelos" if l["scope"] == "aggregate" else l["scope"]
        saida[(l["dataset"], escopo, mapa[l["analysis"]])] = (_num(l["estimate"]), _num(l["ci_low"]), _num(l["ci_high"]))
    return saida


def controle_cr9_pp(ex: base.Execucao, a0_menos_b: Mapping[str, Any], esperado: Mapping[str, Any]) -> None:
    """CR9, números em p.p. que a especificação cita (100 x a fração, como a análise do E1 grava)."""
    for rotulo, (chave, valores) in {
        "Fold 1, reject": (("thousand", "fold0", "reject"), esperado.get("fold0_reject_pp")),
        "agregado, reject": (("thousand", "agregado", "reject"), esperado.get("agregado_reject_pp")),
        "agregado, pares em comum": (("thousand", "agregado", "comum"), esperado.get("agregado_comum_pp")),
    }.items():
        if not valores or chave not in a0_menos_b:
            continue
        est = a0_menos_b[chave]
        for nome, obtido, alvo in (("diferença", est.estimate, valores[0]), ("IC baixo", est.ci_low, valores[1]),
                                   ("IC alto", est.ci_high, valores[2])):
            ex.controle(f"CR9 (p.p.): A0 − B, {rotulo}, {nome}", 100 * obtido, float(alvo),
                        fonte="results/full/e1/csv/nao_inferioridade.csv")


def controle_cr10(ex: base.Execucao, nome: str, scores: Mapping[str, np.ndarray], com_geometria: np.ndarray) -> None:
    """CR10: pares com NaN de S1 e de S2 = pares sem geometria contados de ``tem_geometria``; C sem NaN."""
    sem = ~np.asarray(com_geometria, dtype=bool)
    nans = {b: np.isnan(s) for b, s in scores.items() if b in ("S1", "S2", "C")}
    for b in ("S1", "S2"):
        if b in nans:
            ex.controle(f"CR10: {nome}, pares com NaN de {b}", int(nans[b].sum()), int(sem.sum()), fonte=ESPECIFICACAO)
            ex.controle(f"CR10: {nome}, NaN de {b} exatamente nos pares sem geometria", bool(np.array_equal(nans[b], sem)),
                        True, fonte=ESPECIFICACAO)
    if "S1" in nans and "S2" in nans:
        ex.controle(f"CR10: {nome}, S1 e S2 com NaN nos mesmos pares", bool(np.array_equal(nans["S1"], nans["S2"])), True,
                    fonte=ESPECIFICACAO)
    if "C" in nans:
        ex.controle(f"CR10: {nome}, pares com NaN de C", int(nans["C"].sum()), 0, fonte=ESPECIFICACAO)


def controle_cr11(ex: base.Execucao, nome: str, braco: str, meta_escores: Mapping[str, Any], modelo: Path,
                  embeddings: Path, pares: Path) -> None:
    """CR11: o ``meta`` dos escores do braço aponta para o modelo, os embeddings e os pares usados, e os hashes conferem."""
    ex.controle(f"CR11: {nome}, {braco}, model_sha256", meta_escores.get("model_sha256"), base.sha256_arquivo(modelo),
                fonte=ESPECIFICACAO)
    ex.controle(f"CR11: {nome}, {braco}, embeddings_sha256", meta_escores.get("embeddings_sha256"),
                base.sha256_arquivo(embeddings), fonte=ESPECIFICACAO)
    ex.controle(f"CR11: {nome}, {braco}, pairs_sha256", meta_escores.get("pairs_sha256"), base.sha256_arquivo(pares),
                fonte=ESPECIFICACAO)


# =============================================================================
# Escores e avaliação
# =============================================================================

def nome_do_conjunto(base_nome: str, fold: int) -> str:
    return layout.thousand_pairset_name("test", fold) if base_nome == "thousand" else PAIRSET_DA_BASE[base_nome]


def geometria_por_par(pairs, geo: segcache.SegGeometry) -> np.ndarray:
    """Pares com geometria (definição 4.2.3 nas duas imagens), a partir de ``tem_geometria`` do arquivo lateral."""
    com = [i for i, f in zip(geo.image_ids, geo.has_geometry) if f]
    tem = pairs.align(com) >= 0
    return tem[pairs.idx_a] & tem[pairs.idx_b]


@dataclass
class Conjunto:
    """Um conjunto de pares de um fold (ou de um modelo, no Interval e no Lamp), com os escores de cada sistema."""

    base: str
    fold: int
    nome: str
    pairs: Any
    com_geometria: np.ndarray
    scores: dict[str, np.ndarray] = field(default_factory=dict)
    metas: dict[str, dict] = field(default_factory=dict)
    arquivos: dict[str, Path] = field(default_factory=dict)

    @property
    def n_subjects(self) -> int:
        return int(len(self.pairs.subjects))


def arquivo_de_escores(cfg, braco: str, fold: int, nome: str) -> Path:
    """Arquivo de escores do sistema (A0 e B na pasta do tratamento principal; os braços nas pastas da variante)."""
    if braco == "A0":
        return common.scores_file(cfg, fold, "cnn", nome)
    if braco == "B":
        return common.scores_file(cfg, fold, "openiris", nome)
    return common.scores_file(cfg_do_braco(cfg, braco), fold, BRACOS[braco], nome)


def carregar_conjunto(ex: base.Execucao, base_nome: str, fold: int, geo: segcache.SegGeometry,
                      bracos: Sequence[str]) -> Conjunto:
    nome = nome_do_conjunto(base_nome, fold)
    pairs = ex.pares(nome)
    cj = Conjunto(base=base_nome, fold=fold, nome=nome, pairs=pairs, com_geometria=geometria_por_par(pairs, geo))
    for braco in ("A0", "B", *bracos):
        caminho = arquivo_de_escores(ex.cfg, braco, fold, nome)
        if not caminho.is_file():
            continue
        score, meta = ex.escores_de(caminho)
        if score.shape[0] != pairs.n_pairs:
            raise base.ErroExtensao(f"{caminho}: {score.shape[0]} escores para {pairs.n_pairs} pares")
        cj.scores[braco], cj.metas[braco], cj.arquivos[braco] = score, meta, caminho
    return cj


def _sementes(ex: base.Execucao) -> dict[str, Any]:
    from irisauth.metrics.bootstrap import fold_bootstrap_seeds, repetition_seeds

    e1 = common.e1_settings(ex.cfg)
    semente = int(e1["bootstrap_seed"])
    todas = repetition_seeds(semente, layout.n_folds(ex.cfg) + 3)
    return {"por_fold": fold_bootstrap_seeds(semente, layout.n_folds(ex.cfg)),
            "conjunta": {"thousand": todas[-3], "interval": todas[-2], "lamp": todas[-1]},
            "n_boot": int(e1["n_boot"]), "ci_level": float(e1["ci_level"])}


def multiplicidades(cj: Conjunto, sementes: Mapping[str, Any]) -> tuple[np.ndarray, int]:
    """Multiplicidades do conjunto: por fold no Thousand; conjuntas registradas no Interval e no Lamp (seção 4.9)."""
    from irisauth.metrics.bootstrap import draw_multiplicities

    if cj.base == "thousand":
        semente = int(sementes["por_fold"][cj.fold])
        return draw_multiplicities(cj.n_subjects, int(sementes["n_boot"]), semente), semente
    semente = int(sementes["conjunta"][cj.base])
    ids = np.asarray(cj.pairs.subjects).astype(str)
    uniao = np.unique(ids)
    m = draw_multiplicities(uniao.size, int(sementes["n_boot"]), semente)
    return m[:, np.searchsorted(uniao, ids)], semente


class Avaliador:
    """Avaliação de um conjunto: estimativas pontuais e réplicas por sistema e leitura, com as MESMAS multiplicidades.

    É o que ``irisauth.metrics.bootstrap.paired_bootstrap`` faz por dentro (``PairScoreSet.point`` e ``evaluate``
    com as mesmas multiplicidades), guardado por sistema para não repetir a ordenação de milhões de escores em cada
    contraste. A diferença de dois sistemas é a diferença das estimativas e das réplicas de mesmo índice.
    """

    def __init__(self, cj: Conjunto, sementes: Mapping[str, Any], metricas: Sequence[str] = METRICAS) -> None:
        self.cj = cj
        self.metricas = tuple(metricas)
        self.M, self.semente = multiplicidades(cj, sementes)
        self.ci = float(sementes["ci_level"])
        self._cache: dict[tuple, tuple[dict, dict, dict]] = {}

    def faltantes(self, a: str, b: str, leitura: str) -> np.ndarray | None:
        """Pares fora da leitura ``comum``: sem escore em algum dos dois sistemas.

        Entre C e A0, que têm escore em todos os pares, a leitura de pares em comum é a dos pares com geometria
        (seção 4.7: ``C-A0`` em todos os pares e nos pares com geometria; ``d_geo`` da regra 4.8).
        DESVIO DA ESPECIFICAÇÃO (nome): em ``contrastes.csv`` essa leitura de ``C-A0`` leva o valor ``comum`` da coluna
        ``leitura`` (a seção 6.4 só prevê ``reject``, ``omit`` e ``comum``); o relatório a chama de pares com geometria.
        """
        if leitura != "comum":
            return None
        falt = np.isnan(self.cj.scores[a]) | np.isnan(self.cj.scores[b])
        if {a, b} <= {"A0", "C"}:
            falt = falt | ~np.asarray(self.cj.com_geometria, dtype=bool)
        return falt

    def avaliar(self, sistema: str, leitura: str, faltantes: np.ndarray | None = None) -> tuple[dict, dict, dict]:
        """``(pontual, réplicas, contagens)`` de um sistema numa leitura (``comum`` usa ``faltantes`` e ``omit``)."""
        from irisauth.metrics.bootstrap import PairScoreSet

        chave = (sistema, leitura, None if faltantes is None else hashlib.sha1(np.packbits(faltantes).tobytes()).hexdigest())
        if chave in self._cache:
            return self._cache[chave]
        score = self.cj.scores[sistema]
        politica = "reject" if leitura == "reject" else "omit"
        if faltantes is not None:
            score = np.where(faltantes, np.nan, score).astype(np.float32)
        pairs = self.cj.pairs
        ps = PairScoreSet(score, pairs.label, pairs.subj_a, pairs.subj_b, self.cj.n_subjects, politica)
        pontual = ps.point(self.metricas)
        replicas = ps.evaluate(self.M, self.metricas)
        genuino = pairs.label == 1
        usados = ~np.isnan(score)
        contagens = {"n_genuinos": int(genuino.sum()), "n_impostores": int((~genuino).sum()),
                     "n_genuinos_sem_comparacao": int((genuino & ~usados).sum()),
                     "n_impostores_sem_comparacao": int((~genuino & ~usados).sum()),
                     "n_genuinos_usados": int((genuino & usados).sum()) if politica == "omit" else int(genuino.sum()),
                     "n_impostores_usados": int((~genuino & usados).sum()) if politica == "omit" else int((~genuino).sum())}
        self._cache[chave] = (pontual, replicas, contagens)
        return self._cache[chave]

    def contraste(self, a: str, b: str, leitura: str):
        """``PairedBootstrapResult`` de ``a − b`` na leitura (os mesmos objetos de ``paired_bootstrap``)."""
        from irisauth.metrics.bootstrap import Estimate, PairedBootstrapResult

        falt = self.faltantes(a, b, leitura)
        pa, ra, ca = self.avaliar(a, leitura, falt)
        pb, rb, _ = self.avaliar(b, leitura, falt)
        est_a, est_b, est_d = {}, {}, {}
        for m in self.metricas:
            est_a[m] = Estimate.from_samples(m, pa[m], ra[m], self.ci)
            est_b[m] = Estimate.from_samples(m, pb[m], rb[m], self.ci)
            est_d[m] = Estimate.from_samples(m, pa[m] - pb[m], ra[m] - rb[m], self.ci)
        meta = {"seed": self.semente, "n_subjects": self.cj.n_subjects, "n_boot": int(self.M.shape[0]),
                "nan_policy": "reject" if leitura == "reject" else "omit", "leitura": leitura,
                "n_genuinos_usados": ca["n_genuinos_usados"], "n_impostores_usados": ca["n_impostores_usados"]}
        return PairedBootstrapResult(a=est_a, b=est_b, diff=est_d, meta=meta)


def imagens_sem_embedding(cj: Conjunto, sistema: str) -> tuple[int, int]:
    """``(n_imagens, n_imagens_sem_embedding)`` do conjunto, pelo ``meta`` dos escores."""
    meta = cj.metas.get(sistema) or {}
    n = int(meta.get("n_images", len(cj.pairs.image_ids)))
    return n, int(meta.get("n_images_without_template", 0) or 0)


# =============================================================================
# R0 (seção 4.5) e resumo do cache
# =============================================================================

def r0_de_pixels(imagens: np.ndarray, pairs, imagens_da_media: np.ndarray | None = None) -> float:
    """EER de pixels do procedimento P1 (seção 6.5 do protocolo): cosseno depois de subtraída a média por pixel.

    ``imagens``: uint8 (n, H, W) na ordem de ``pairs.image_ids``; ``imagens_da_media``: as imagens das quais sai a
    média por pixel (padrão: as mesmas). Vetores de 0 a 255 em float64, média subtraída, norma 1, produto interno e
    a EER de ``irisauth.metrics.biometric`` (``reject``; não há escore NaN).
    """
    from irisauth.metrics import biometric

    x = np.asarray(imagens, dtype=np.float64).reshape(len(imagens), -1)
    base_media = x if imagens_da_media is None else np.asarray(imagens_da_media, dtype=np.float64).reshape(
        len(imagens_da_media), -1)
    x = x - base_media.mean(axis=0)
    norma = np.linalg.norm(x, axis=1)
    x = x / np.where(norma > 0, norma, 1.0)[:, None]
    with np.errstate(all="ignore"):
        gram = x @ x.T
    score = gram[pairs.idx_a, pairs.idx_b]
    genuine, impostor = biometric.split_scores(score, pairs.label)
    return float(biometric.eer(genuine, impostor, "reject"))


def _linhas_do_cache(ids_do_cache: Sequence[str], ids: Sequence[str]) -> np.ndarray:
    pos = {str(i): k for k, i in enumerate(ids_do_cache)}
    faltam = [i for i in ids if str(i) not in pos]
    if faltam:
        raise base.ErroExtensao(f"{len(faltam)} imagens fora do cache (ex.: {faltam[0]})")
    return np.asarray([pos[str(i)] for i in ids], dtype=np.int64)


def r0_dos_bracos(ex: base.Execucao, bracos: Sequence[str] = ("S1", "S2", "C"), fold: int = 0) -> list[dict]:
    """``R0`` de cada braço no fold 0 e o de A0 (referência, 0,2443), anotados antes do treino do braço."""
    from irisauth.data import preprocess
    from irisauth.models.train import load_training_tables

    cfg = ex.cfg
    linhas = []
    pares_a0 = ex.pares(layout.thousand_pairset_name("val", fold))
    imagens_a0, ids_a0 = preprocess.load_cache(cfg, "thousand", build=False)
    x = np.asarray(imagens_a0[_linhas_do_cache(ids_a0, [str(i) for i in pares_a0.image_ids])])
    r0_a0 = r0_de_pixels(x, pares_a0)
    linhas.append({"braco": "A0", "fold": fold, "n_imagens": len(pares_a0.image_ids), "n_genuinos": pares_a0.n_genuine,
                   "n_impostores": pares_a0.n_impostor, "r0": r0_a0})
    for braco in bracos:
        vcfg = cfg_do_braco(cfg, braco)
        tabelas = load_training_tables(vcfg, fold)
        pares = tabelas.pairset
        imagens, ids = segcache.load_input_cache(vcfg, "thousand", build=False)
        ids_val = [str(i) for i in pares.image_ids]
        x = np.asarray(imagens[_linhas_do_cache(ids, ids_val)])
        # A média por pixel sai só das imagens de validação com geometria do fold 0 (todas as de pares.image_ids).
        linhas.append({"braco": braco, "fold": fold, "n_imagens": len(ids_val), "n_genuinos": pares.n_genuine,
                       "n_impostores": pares.n_impostor, "r0": r0_de_pixels(x, pares)})
    return linhas


def resumo_do_cache(cfg, bases: Sequence[str]) -> list[dict]:
    """Linhas de ``cache_resumo.csv``: contagens, SHA-256, fração válida f e a resolução efetiva (seção 4.4.4)."""
    linhas = []
    for base_nome in bases:
        geo = segcache.load_geometry(cfg, base_nome)
        manifest = layout.load_manifest(cfg, base_nome)
        rows = geo.rows_with_geometry
        largura = manifest["width"].astype(float).to_numpy()[rows]
        diam_olho = 2.0 * geo.crop[rows, 2] * 150.0 / largura
        razao = 120.0 / diam_olho
        # f = pixels verdadeiros de M_rec / 22.500, contados nos bits empacotados (sem desempacotar 20 mil máscaras)
        bits = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        frac = (bits[geo.masks[rows]].sum(axis=1, dtype=np.int64) / float(22500)) if rows.size else np.zeros(0)
        q = lambda v, p: float(np.percentile(v, p)) if v.size else None  # noqa: E731
        for kind in segcache.SEGMENTED_INPUTS:
            _, meta_path = segcache.segcache_paths(cfg, base_nome, kind)
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            linhas.append({
                "base": base_nome, "entrada": kind, "n_imagens": len(geo.image_ids), "n_com_geometria": int(rows.size),
                "npy_sha256": meta.get("npy_sha256"), "opencv_version": meta.get("opencv_version"),
                "n_decodificacao_diferente": int((~geo.decod_equal[rows]).sum()),
                "f_minimo": float(frac.min()) if frac.size else None, "f_p0_1": q(frac, 0.1), "f_p1": q(frac, 1),
                "f_p5": q(frac, 5), "f_mediana": q(frac, 50), "f_p95": q(frac, 95), "f_p99": q(frac, 99),
                "f_p99_9": q(frac, 99.9), "f_maximo": float(frac.max()) if frac.size else None,
                "diametro_olho_inteiro_p5": q(diam_olho, 5), "diametro_olho_inteiro_mediana": q(diam_olho, 50),
                "diametro_olho_inteiro_p95": q(diam_olho, 95), "diametro_recorte": 120.0,
                "razao_p5": q(razao, 5), "razao_mediana": q(razao, 50), "razao_p95": q(razao, 95),
            })
    return linhas


def controle_cr5(ex: base.Execucao, bracos: Sequence[str] = ("S1", "S2", "C")) -> list[dict]:
    """CR5: por fold, imagens de treino, classes e pares de validação com geometria de cada braço, iguais aos
    derivados do índice do X02 (contados aqui sem passar pelo cache segmentado)."""
    from irisauth.models.train import load_training_tables

    cfg = ex.cfg
    indice = segcache.read_x02_index(segcache.x02_index_path(cfg, "thousand"), "thousand")
    com = {i for i, f in zip(indice.image_ids, indice.has_geometry) if f}
    saida = []
    for fold in layout.folds(cfg):
        split = layout.load_split(cfg, fold)
        manifest = layout.load_manifest(cfg, "thousand")
        treino = manifest[manifest["subject_id"].isin(set(split["train_subjects"])) & manifest["image_id"].isin(com)]
        val = layout.load_pairs(cfg, layout.thousand_pairset_name("val", fold))
        restritos = segcache.restrict_pairset(val, com)
        esperado = {"n_imagens_treino": int(len(treino)), "n_classes": int(treino["class_id"].nunique()),
                    "n_genuinos_val": restritos.n_genuine, "n_impostores_val": restritos.n_impostor}
        for braco in bracos:
            t = load_training_tables(cfg_do_braco(cfg, braco), fold)
            obtido = {"n_imagens_treino": int(len(t.train_df)), "n_classes": len(t.class_ids),
                      "n_genuinos_val": t.pairset.n_genuine, "n_impostores_val": t.pairset.n_impostor}
            for chave in esperado:
                ex.controle(f"CR5: {braco}, fold {fold}, {chave}", obtido[chave], esperado[chave], fonte=ESPECIFICACAO)
            saida.append({"braco": braco, "fold": fold, **obtido})
    return saida


# =============================================================================
# Treino por braço (seção 6.4, treino_por_braco.csv; critérios G1 a G3)
# =============================================================================

def criterios_com_valores(historico: Sequence[Mapping[str, Any]], r0: float, w: int = 10) -> dict[str, Any]:
    """G1, G2 e G3 (a), (b), (c) da tabela P2 do protocolo, com os valores lidos (mesmas contas do X01)."""
    h = {int(float(l["epoch"])): l for l in historico}
    n = max(h) if h else 0
    v = lambda e, c: float(h[e][c])  # noqa: E731
    out: dict[str, Any] = {}
    faltam = f"não lido ({n} épocas)"
    e3 = int(w) + 10
    if n >= 5:
        out["g1_loss_no_margin"], out["g1_train_acc"] = v(5, "loss_no_margin"), v(5, "train_acc_no_margin")
        out["g1"] = "FALHA" if out["g1_loss_no_margin"] > 7.27 or out["g1_train_acc"] < 0.01 else "passa"
    else:
        out["g1"] = faltam
    if n >= 10:
        out["g2_train_acc"] = v(10, "train_acc_no_margin")
        out["g2"] = "FALHA" if out["g2_train_acc"] < 0.10 else "passa"
    else:
        out["g2"] = faltam
    if n >= e3:
        acc = v(e3, "train_acc_no_margin")
        menor = min(v(e, "val_eer") for e in range(1, e3 + 1))
        tarde = sum(v(e, "loss_no_margin") for e in range(e3 - 2, e3 + 1)) / 3.0
        cedo = sum(v(e, "loss_no_margin") for e in range(int(w) - 2, int(w) + 1)) / 3.0
        out.update(g3a_train_acc=acc, g3a="FALHA" if acc < 0.30 else "passa", g3b_menor_val_eer=menor, g3b_r0=float(r0),
                   g3b="FALHA" if menor >= float(r0) else "passa", g3c_media_tarde=tarde, g3c_media_cedo=cedo,
                   g3c="FALHA" if (acc < 0.90 and tarde > 0.95 * cedo) else "passa")
        # X03, AJUSTE de 21/11/2026 (adendo 7, D15): sem R0 finito, G3 (b) não é lido (antes, a comparação com NaN dava
        # "passa"); G3 só passa com as três partes lidas e aprovadas.
        if not _finito(r0):
            out["g3b"] = f"não lido ({MOTIVO_R0_NAO_LIDO})"
        if "FALHA" in (out["g3a"], out["g3b"], out["g3c"]):
            out["g3"] = "FALHA"
        else:
            out["g3"] = "passa" if out["g3b"] == "passa" else out["g3b"]  # X03, AJUSTE de 21/11/2026 (adendo 7, D15)
    else:
        out.update(g3a=faltam, g3b=faltam, g3c=faltam, g3=faltam)
    return out


def primeira_falha(c: Mapping[str, Any]) -> tuple[str, str, str] | None:
    """``(critério, valor, limiar)`` do primeiro critério que falhou, para a frase de 7.9 (``None`` se nenhum)."""
    if c.get("g1") == "FALHA":
        if c["g1_loss_no_margin"] > 7.27:
            return "G1", f"loss_no_margin de {_dec(c['g1_loss_no_margin'], 3)}", "7,27"
        return "G1", f"train_acc_no_margin de {_dec(c['g1_train_acc'], 3)}", "0,01"
    if c.get("g2") == "FALHA":
        return "G2", f"train_acc_no_margin de {_dec(c['g2_train_acc'], 3)}", "0,10"
    if c.get("g3a") == "FALHA":
        return "G3 (a)", f"train_acc_no_margin de {_dec(c['g3a_train_acc'], 3)}", "0,30"
    if c.get("g3b") == "FALHA":
        return "G3 (b)", f"menor val_eer de {_dec(c['g3b_menor_val_eer'], 4)}", f"R0 de {_dec(c['g3b_r0'], 4)}"
    if c.get("g3c") == "FALHA":
        return ("G3 (c)", f"média de loss_no_margin de {_dec(c['g3c_media_tarde'], 3)}",
                f"0,95 x {_dec(c['g3c_media_cedo'], 3)}")
    return None


def treino_do_braco(ex: base.Execucao, braco: str, fold: int, r0: float | None) -> dict[str, Any] | None:
    """Linha de ``treino_por_braco.csv`` a partir de ``model_meta.json`` e ``history.csv`` (``None`` sem modelo)."""
    vcfg = cfg_do_braco(ex.cfg, braco)
    pasta = layout.e1_dir(vcfg, fold)
    meta_path, hist_path = pasta / "model_meta.json", pasta / "history.csv"
    if not meta_path.is_file():
        return None
    meta = ex.json_entrada(meta_path)
    historico = ex.csv_entrada(hist_path) if hist_path.is_file() else []
    w = int(meta.get("first_full_margin_epoch", 11)) - 1
    criterios = criterios_com_valores(historico, r0 if r0 is not None else NAN, w) if historico else {}
    return {
        "braco": braco, "fold": fold, "fold_rotulo": base.rotulo_fold(fold), "semente_do_fold": meta.get("fold_seed"),
        "n_imagens_treino": (meta.get("data") or {}).get("n_train_images"), "n_classes": meta.get("num_classes"),
        "passos_por_epoca": meta.get("steps_per_epoch"), "epocas": meta.get("epochs_run"),
        "melhor_epoca": meta.get("best_epoch"), "stop_reason": meta.get("stop_reason"),
        "extensao_p4": bool(meta.get("extensions")), "retomadas": len(meta.get("resumed_at_epochs") or []),
        "val_eer": meta.get("val_eer"), "train_seconds": meta.get("train_seconds"),
        "fingerprint": meta.get("fingerprint"), "model_sha256": meta.get("model_sha256"),
        "codigo_id": meta.get("code_id"), **criterios,
    }


# =============================================================================
# Etapas
# =============================================================================

def bases_na_avaliacao(ex: base.Execucao) -> list[str]:
    """Bases que o X03 avalia: as do X02 que passaram nos limites (seção 4.3) e têm cache segmentado.

    X03, AJUSTE de 22/11/2026 (adendo 11, D24): com o resumo do X02 presente e ``pode_comecar`` falso, recusa
    (``ErroExtensao``, "pelo resumo do X02 o X03 não pode começar: …") em todo perfil, não só no de resultado.
    """
    resumo_path = Path(ex.cfg.paths.results) / "x02_geometria" / "resumo.json"
    if resumo_path.is_file():
        resumo = ex.json_entrada(resumo_path)
        dentro = [b for b in (resumo.get("x03") or {}).get("bases_na_avaliacao") or [] if b in BASES]
        # X03, AJUSTE de 22/11/2026 (adendo 11, D24): a recusa com o motivo do resumo vale também nos perfis que não
        # são de resultado (antes, só no perfil de resultado; na fumaça, a etapa r0 seguia e parava em "o cache
        # segmentado do Thousand não existe", mensagem que fica só para quando o resumo deixa começar e falta o cache)
        if not (resumo.get("x03") or {}).get("pode_comecar"):
            raise base.ErroExtensao("pelo resumo do X02 o X03 não pode começar: "
                                    + "; ".join((resumo.get("x03") or {}).get("motivos") or ["?"]))
    elif ex.perfil["is_result"]:
        raise base.ErroExtensao(f"{resumo_path} ausente: o X03 só começa depois da etapa conferir do X02")
    else:
        dentro = list(BASES)
    # X03, AJUSTE de 21/11/2026: com o resumo do X02, uma base que ele põe na avaliação e que não tem cache segmentado
    # é erro (só a base que o X02 marca como fora, ou cortada, fica fora; seções 4.3 e 9.4).
    faltam = [b for b in dentro if not segcache.geometry_path(ex.cfg, b).is_file()] if resumo_path.is_file() else []
    if faltam:
        raise base.ErroExtensao(f"o resumo do X02 põe {faltam} na avaliação do X03, mas falta o cache segmentado "
                                f"({segcache.geometry_path(ex.cfg, faltam[0])}); monte-o com irisauth.data.segcache")
    return [b for b in dentro if segcache.geometry_path(ex.cfg, b).is_file()]


def frases_das_bases_fora(ex: base.Execucao) -> dict[str, list[str]]:
    """X03, AJUSTE de 21/11/2026: bases fora da avaliação do X03 pelo resumo do X02, com o motivo (seções 4.3 e 9.4).

    Limite não atendido: a frase do item 3 de 7.2 ("O limite {LPx} não foi atendido no {base} ({valor} contra
    {faixa}). A base ficou fora da avaliação do X03. Os limites não foram ajustados."), escrita pela mesma função do
    X02. Base cortada (9.4, item 2): DESVIO DA ESPECIFICAÇÃO, a especificação não fixa frase para o relatório do X03;
    esta é ``FRASE_BASE_CORTADA``.
    """
    from irisauth.experiments.a1 import x02_geometria

    saida: dict[str, list[str]] = {}
    for nome, info in sorted(segcache.bases_fora_pelo_x02(ex.cfg).items()):
        if info["motivo"] == "limite" and info["limites"]:
            saida[nome] = x02_geometria.frases_plausibilidade(info["limites"], "thousand")
        elif info["motivo"] == "limite":
            saida[nome] = [f"O {nome_da_base(nome)} ficou fora da avaliação do X03 pelos limites do X02 (o resumo do "
                           "X02 não traz a linha do limite). Os limites não foram ajustados."]
        else:
            saida[nome] = [FRASE_BASE_CORTADA.format(base=nome_da_base(nome))]
    return saida


# X03, AJUSTE de 21/11/2026 (DESVIO DA ESPECIFICAÇÃO: frase não fixada; seção 9.4, item 2).
FRASE_BASE_CORTADA = ("O {base} não foi executado no X02 (corte registrado, seção 9.4, item 2): a base não tem geometria "
                      "e ficou fora da avaliação do X03.")


def etapa_r0(ex: base.Execucao) -> dict[str, Any]:
    """Etapa ``r0``: CR0, CR3, CR4, CR5, ``R0`` dos três braços e ``cache_resumo.csv``."""
    from irisauth.data import preprocess

    cfg = ex.cfg
    cr0 = controle_cr0(ex, "antes da etapa r0")
    bases = bases_na_avaliacao(ex)
    if "thousand" not in bases:
        raise base.ErroExtensao("o cache segmentado do Thousand não existe: o X03 não começa")
    for base_nome in bases:  # CR3: caches de A0 (SHA-256 e canário), sem reconstruir
        imagens, _ = preprocess.load_cache(cfg, base_nome, build=False)
        try:
            preprocess.check_cache(cfg, base_nome, imagens, preprocess.read_cache_meta(cfg, base_nome), full=True)
            ok = True
        except RuntimeError as exc:
            ok = str(exc)
        ex.controle(f"CR3: cache de A0, {base_nome}", ok, True, fonte="irisauth.data.preprocess --verify")
    cr4 = {}
    for base_nome in bases:  # CR4: cache segmentado
        geo = segcache.load_geometry(cfg, base_nome)
        for kind in segcache.SEGMENTED_INPUTS:
            npy, meta_path = segcache.segcache_paths(cfg, base_nome, kind)
            # o SHA-256 do .npy é conferido por check_segcache(full=True) e fica no resumo desta etapa
            meta = ex.json_entrada(meta_path)
            try:
                rel = segcache.check_segcache(cfg, base_nome, kind, np.load(npy, mmap_mode="r"), meta, geo, full=True)
                ok = True
            except (segcache.SegCacheError, FileNotFoundError) as exc:
                rel, ok = {"erro": str(exc)}, str(exc)
            ex.controle(f"CR4: cache segmentado, {base_nome}, {kind}", ok, True, fonte=ESPECIFICACAO)
            cr4[f"{base_nome}/{kind}"] = rel
    cr5 = controle_cr5(ex)
    r0 = r0_dos_bracos(ex)
    a0 = next(l for l in r0 if l["braco"] == "A0")
    if ex.perfil["is_result"]:
        ex.controle("R0 de A0 pelo procedimento P1 (arredondado a 4 casas)", round(a0["r0"], 4),
                    float(ex.parametros["r0_a0"]), fonte="docs/protocolo.md, seção 6.5, P1")
    ex.tabela("r0_por_braco.csv", r0)
    ex.tabela("cache_resumo.csv", resumo_do_cache(cfg, bases))
    cr0_depois = controle_cr0(ex, "depois da etapa r0")
    resumo = {"etapa": "r0", "bases": bases, "r0": {l["braco"]: l["r0"] for l in r0}, "cr5": cr5,
              "cr4": {k: {kk: vv for kk, vv in v.items() if kk != "canary_rows"} for k, v in cr4.items()},
              "cr0": {"antes": cr0, "depois": cr0_depois}}
    ex.json("r0.json", resumo)
    ex.finalizar(resumo)
    return resumo


def _estimativa_do_fold(av: Avaliador, a: str, b: str, leitura: str, metrica: str = "eer"):
    return av.contraste(a, b, leitura).diff[metrica]


def etapa_controle_c(ex: base.Execucao) -> dict[str, Any]:
    """Etapa ``controle_c``: regra 4.8 no Fold 1, com os escores de A0 já gravados."""
    cfg, p = ex.cfg, ex.parametros
    geo = segcache.load_geometry(cfg, "thousand")
    cj = carregar_conjunto(ex, "thousand", 0, geo, ("C",))
    for sistema in ("A0", "C"):
        if sistema not in cj.scores:
            raise base.ErroExtensao(f"faltam os escores de {sistema} no teste do Fold 1: a regra 4.8 vem depois da "
                                    "avaliação do fold de índice 0 de C")
    controle_cr10(ex, cj.nome, cj.scores, cj.com_geometria)
    av = Avaliador(cj, _sementes(ex))
    todos = _estimativa_do_fold(av, "C", "A0", "reject")
    geo_est = _estimativa_do_fold(av, "C", "A0", "comum")
    limite = float(p["limite_extensao_c"])
    manda = regra_de_extensao(todos.estimate, geo_est.estimate, limite)
    agora = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    linha = {"fold": 0, "d_todos": todos.estimate, "ic_baixo": todos.ci_low, "ic_alto": todos.ci_high,
             "d_geo": geo_est.estimate, "ic_baixo_geo": geo_est.ci_low, "ic_alto_geo": geo_est.ci_high,
             "limite_pp": 100 * limite, "regra_manda_estender": manda, "limite_de_data_e_hora": p["prazo_extensao_c"],
             "gpu_livre_em": None, "decisao_registrada_em": agora, "extensao_executada": None}
    ex.tabela("controle_c.csv", [linha])
    # X03, AJUSTE de 21/11/2026 (adendo 7, D11): na frase gravada em controle_c.json, o prazo por extenso (fora de
    # parênteses); os campos de valor (limite_de_data_e_hora, decisao_registrada_em) continuam ISO.
    resumo = {"etapa": "controle_c", **linha,
              "frase": ("A regra 4.8 manda estender o braço C aos folds de índice 1 a 4, se a GPU estiver livre para "
                        f"isso até {prazo_por_extenso(p['prazo_extensao_c'])}." if manda else
                        "A regra 4.8 não manda estender o braço C: ele fica só no Fold 1.")}
    ex.json("controle_c.json", resumo)
    ex.finalizar(resumo)
    return resumo


def _desvio_x01(cfg) -> dict[str, float]:
    """Desvio padrão entre treinos medido no X01 (``dispersao_resumo.csv`` da última etapa), por base; vazio sem ele.

    DESVIO DA ESPECIFICAÇÃO (leitura): a seção 4.10 não diz qual número do X01 entra na coluna; aqui é o
    ``desvio_combinado`` da EER, conjunto ``todas``, da etapa mais recente do X01 (2, senão 1).
    """
    pasta = Path(cfg.paths.results) / "x01_replicas"
    for etapa in ("etapa2", "etapa1"):
        caminho = pasta / etapa / "dispersao_resumo.csv"
        if caminho.is_file():
            saida = {}
            for l in base.linhas_csv(caminho):
                if l.get("metrica") == "eer" and l.get("conjunto") == "todas":
                    saida[l["base"]] = _num(l["desvio_combinado"])
            return saida
    return {}


def _linha_contraste(nome: str, base_nome: str, escopo: str, leitura: str, metrica: str, res, n_folds: int = 1,
                     por_fold: Sequence[float] | None = None, semente: Any = None, desvio_x01: float | None = None,
                     ic_t4: tuple[float, float] = (NAN, NAN), meta: Mapping | None = None,
                     n_planejados: int = 5) -> dict[str, Any]:
    est = res.diff[metrica]
    if por_fold is None:
        rot = rotulo_do_fold(est.ci_low, est.ci_high, metrica)
        abaixo = int(est.estimate < 0)
        acima = int(est.estimate > 0)
    else:
        rot = rotulo_agregado(est.estimate, est.ci_low, est.ci_high, por_fold, metrica)
        abaixo = sum(1 for v in por_fold if v < 0)
        acima = sum(1 for v in por_fold if v > 0)
        if len(por_fold) < int(n_planejados):
            rot += f" (agregado parcial, {len(por_fold)} de {int(n_planejados)} folds)"
    meta = meta or {}
    # X03, AJUSTE de 22/11/2026 (adendo 11, D23): sem par usado, o rótulo "não calculado" (nunca "inclui zero" nem um
    # dos três rótulos de 7.3) e os campos numéricos do resultado vazios
    nao_calculado = sem_par_usado(meta.get("n_genuinos_usados"), meta.get("n_impostores_usados"), est.n_valid)
    if nao_calculado:
        rot, abaixo, acima = ROTULO_NAO_CALCULADO, None, None
    linha = {"contraste": nome, "base": base_nome, "escopo": escopo, "leitura": leitura, "metrica": metrica,
             "estimativa_primeiro": res.a[metrica].estimate, "estimativa_segundo": res.b[metrica].estimate,
             "diferenca": est.estimate, "ic_baixo": est.ci_low, "ic_alto": est.ci_high, "erro_padrao": est.std_error,
             "n_boot": est.n_boot, "n_validas": est.n_valid, "semente_bootstrap": semente,
             "n_genuinos_usados": meta.get("n_genuinos_usados"), "n_impostores_usados": meta.get("n_impostores_usados"),
             "n_folds": n_folds, "n_folds_abaixo_de_zero": abaixo, "n_folds_acima_de_zero": acima, "rotulo": rot,
             "ic_t4_baixo": ic_t4[0], "ic_t4_alto": ic_t4[1], "desvio_entre_treinos_x01": desvio_x01}
    if nao_calculado:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
        linha.update(dict.fromkeys(CAMPOS_NUMERICOS_NAO_CALCULADO, NAN))
    return linha


def _linha_contraste_sem_folds(nome: str, base_nome: str, escopo: str, leitura: str, metrica: str, n_boot: int,
                               desvio_x01: float | None = None) -> dict[str, Any]:
    """X03, AJUSTE de 22/11/2026 (adendo 11, D23): linha agregada de um contraste sem nenhum fold com par usado.

    Rótulo "não calculado", os campos numéricos do resultado vazios, nenhum fold no agregado (``n_folds`` = 0) e
    nenhum par usado; ``n_boot`` e o desvio do X01 como nas outras linhas agregadas.
    """
    return {"contraste": nome, "base": base_nome, "escopo": escopo, "leitura": leitura, "metrica": metrica,
            **dict.fromkeys(CAMPOS_NUMERICOS_NAO_CALCULADO, NAN), "n_boot": int(n_boot), "n_validas": 0,
            "semente_bootstrap": None, "n_genuinos_usados": 0, "n_impostores_usados": 0, "n_folds": 0,
            "n_folds_abaixo_de_zero": None, "n_folds_acima_de_zero": None, "rotulo": ROTULO_NAO_CALCULADO,
            "desvio_entre_treinos_x01": desvio_x01}


#: X03, AJUSTE de 21/11/2026 (adendo 7, D15): registros das etapas r0 e controle_c que a etapa analisar lê
REGISTRO_R0 = Path("r0_por_braco.csv")
REGISTRO_CONTROLE_C = Path("etapas") / "controle_c" / "PROCEDENCIA.json"


def registros_das_etapas(ex: base.Execucao, provisoria: bool) -> tuple[Path, Path]:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D15): ``r0_por_braco.csv`` e o registro da etapa controle_c.

    Análise provisória (rascunho): da pasta oficial do bloco (``<results>/x03_segmentacao``), só leitura, quando
    existem; senão, da pasta do rascunho, como antes. Análise final: da pasta do bloco; recusa rodar (``ErroExtensao``)
    se faltar um deles. A etapa controle_c que falhou (fold de índice 0 de C sem escores) também deixa o registro
    (``PROCEDENCIA.json`` com ``concluida: false``), e ele basta.

    X03, AJUSTE de 21/11/2026 (adendo 7, D17): na análise final, o registro de falha só basta quando o fold de índice 0
    de C não tem modelo; a conferência é a de :func:`conferir_registro_controle_c`, chamada logo depois desta.
    """
    proprios = (ex.dir_bloco / REGISTRO_R0, ex.dir_bloco / REGISTRO_CONTROLE_C)
    if provisoria:
        oficial = Path(ex.cfg.paths.results) / BLOCO
        return tuple(oficial / rel if (oficial / rel).is_file() else proprio  # type: ignore[return-value]
                     for rel, proprio in zip((REGISTRO_R0, REGISTRO_CONTROLE_C), proprios))
    faltam = [str(c) for c in proprios if not c.is_file()]
    if faltam:
        raise base.ErroExtensao(
            "a análise final do X03 não roda sem os registros das etapas anteriores: falta "
            + " e ".join(faltam) + ". Rode antes a etapa r0 (antes do primeiro treino) e a etapa controle_c (depois "
            "da avaliação do fold de índice 0 de C; se esse fold ficou sem modelo, a etapa falha e o registro da falha "
            "basta).")
    return proprios


def conferir_registro_controle_c(ex: base.Execucao, registro_c: Path) -> None:
    """X03, AJUSTE de 21/11/2026 (adendo 7, D17): o registro da etapa controle_c que a análise final aceita.

    O registro de falha da etapa (``concluida: false``) só é aceito quando o fold de índice 0 do braço C não tem modelo
    (sem ``model_meta.json``; caso da D12). Com modelo de C nesse fold, a análise final exige o registro de sucesso
    (``concluida: true``) com a decisão da regra 4.8 (``regra_manda_estender`` verdadeiro ou falso); sem ele, recusa
    rodar (``ErroExtensao``) e diz para rodar de novo a etapa controle_c. A análise provisória não passa por aqui.
    """
    if 0 not in layout.folds(ex.cfg):
        return
    modelo_c0 = layout.e1_dir(cfg_do_braco(ex.cfg, "C"), 0) / "model_meta.json"
    if not modelo_c0.is_file():
        return
    try:
        registro = common.read_json(registro_c, default={}) or {}
    except ValueError:  # JSON ilegível: não é registro de sucesso
        registro = {}
    resumo = registro.get("resumo") if isinstance(registro, dict) else None
    decisao = resumo.get("regra_manda_estender") if isinstance(resumo, dict) else None
    concluida = registro.get("concluida") if isinstance(registro, dict) else None
    if concluida is True and isinstance(decisao, bool):
        return
    raise base.ErroExtensao(
        f"a análise final do X03 não aceita o registro da etapa controle_c em {registro_c}: o fold de índice 0 de C tem "
        f"modelo ({modelo_c0}), e o registro não é o de uma etapa controle_c concluída com a decisão da regra 4.8 "
        f"(concluida: {concluida}; regra_manda_estender: {decisao}). O registro de falha só basta quando esse fold não "
        "tem modelo. Rode de novo a etapa controle_c (--etapa controle_c, depois da avaliação do fold de índice 0 de C) "
        "e, depois dela, a análise.")


def etapa_analisar(ex: base.Execucao, figuras: bool = True, provisoria: bool = False) -> dict[str, Any]:
    """Etapa ``analisar``: controles, métricas, contrastes, rótulos, frases, tabelas, figuras e relatório.

    X03, AJUSTE de 21/11/2026: ``provisoria`` (``--analise-provisoria``) é a análise provisória da seção 7.7, antes do
    prazo da extensão do braço C (:func:`conferir_prazo_da_extensao`).
    """
    from irisauth.metrics.bootstrap import aggregate_repetitions

    cfg, p = ex.cfg, ex.parametros
    # X03, AJUSTE de 21/11/2026 (adendo 7, D15): de onde vêm o R0 e o registro da etapa controle_c (a provisória lê
    # os da pasta oficial; a final recusa rodar sem eles), antes de qualquer conta
    r0_csv, registro_c_path = registros_das_etapas(ex, provisoria)
    if not provisoria:  # X03, AJUSTE de 21/11/2026 (adendo 7, D17): registro de falha só sem modelo de C no Fold 1
        conferir_registro_controle_c(ex, registro_c_path)
    cr0_antes = controle_cr0(ex, "antes da análise")
    controle_cr6(ex)
    sementes = _sementes(ex)
    bases = bases_na_avaliacao(ex)
    fora_do_x03 = frases_das_bases_fora(ex)  # X03, AJUSTE de 21/11/2026: bases fora pelo X02 (seções 4.3 e 9.4)
    geos = {b: segcache.load_geometry(cfg, b) for b in bases}
    for b, geo in geos.items():
        ex.entrada(geo.path)
    folds_plan = layout.folds(cfg)
    desvio = _desvio_x01(cfg)

    # ---- treino por braço e R0 (etapa r0) ----
    # X03, AJUSTE de 21/11/2026 (adendo 7, D15): r0_csv vem de registros_das_etapas (antes, sempre ex.dir_bloco)
    r0 = {l["braco"]: _num(l["r0"]) for l in ex.csv_entrada(r0_csv)} if r0_csv.is_file() else {}
    treino = [t for braco in ("S1", "S2", "C") for k in folds_plan
              if (t := treino_do_braco(ex, braco, k, r0.get(braco))) is not None]
    ids_codigo = sorted({str(t["codigo_id"]) for t in treino if t.get("codigo_id")})
    if ex.oficial and ex.perfil["is_result"]:
        ex.controle("cópia única: treinos dos braços e análise saem da mesma cópia congelada", ids_codigo,
                    [ex.codigo_id], fonte=f"{ESPECIFICACAO}, seção 9.2")
    # X03, AJUSTE de 21/11/2026: seção 7.7, conferida antes da passagem pelos conjuntos com a decisão já registrada
    # pela etapa controle_c (e de novo abaixo, com a regra 4.8 refeita na análise).
    folds_c = [int(t["fold"]) for t in treino if t["braco"] == "C"]
    # Correção da verificação (agente de IA, 21/11/2026): folds de C com treino lançado (train.log), com ou sem modelo.
    from irisauth.models.train import LOG_FILENAME

    cfg_c = cfg_do_braco(cfg, "C")
    lancados_c = [k for k in folds_plan if k != 0 and (layout.e1_dir(cfg_c, k) / LOG_FILENAME).is_file()]
    # X03, AJUSTE de 21/11/2026 (adendo 7, D5): a extensão de C foi lançada se algum fold de índice 1 a 4 de C tem
    # train.log (lancados_c) ou modelo (folds_c; num treino real, todo fold com modelo também tem train.log).
    extensao_c_lancada = any(k != 0 for k in (*lancados_c, *folds_c))
    # X03, AJUSTE de 21/11/2026 (adendo 7, D12): fold de índice 0 de C sem modelo: nenhum contraste com C é calculado
    c_sem_modelo_no_fold0 = 0 in folds_plan and 0 not in folds_c
    # X03, AJUSTE de 21/11/2026 (adendo 7, D15): registro_c_path vem de registros_das_etapas (antes, ex.dir_bloco)
    registro_c = ((common.read_json(registro_c_path, default={}) or {}).get("resumo") or {})
    if registro_c.get("regra_manda_estender") is not None:
        ex.provisoria = conferir_prazo_da_extensao(ex, registro_c["regra_manda_estender"], folds_c, provisoria,
                                                   lancados_c)

    # ---- passagem pelos conjuntos ----
    from irisauth.experiments.e1_analysis import ROC_FMR_GRID, _evaluate, _metric_value
    from irisauth.metrics import biometric

    alvos = [float(m.split("=", 1)[1]) for m in METRICAS if m.startswith("fnmr@fmr=")]
    metricas_rows: list[dict] = []
    pontuais: dict[tuple, dict] = {}
    resultados: dict[tuple, dict[int, Any]] = {}     # (contraste, base, leitura) -> {fold: resultado}
    a0b: dict[tuple, dict[int, Any]] = {}
    contagens_s: dict[tuple, dict] = {}
    curvas: dict[tuple, list] = {}
    bootstrap_arrays: dict[str, dict[str, np.ndarray]] = {}
    for base_nome in bases:
        for fold in folds_plan:
            cj = carregar_conjunto(ex, base_nome, fold, geos[base_nome], ("S1", "S2", "C"))
            if "A0" not in cj.scores or "B" not in cj.scores:
                raise base.ErroExtensao(f"faltam os escores registrados de A0 ou de B em {cj.nome}, fold {fold}")
            controle_cr10(ex, f"{cj.nome} (fold {fold})", cj.scores, cj.com_geometria)
            for braco in ("S1", "S2", "C"):
                if braco not in cj.scores:
                    continue
                vcfg = cfg_do_braco(cfg, braco)
                controle_cr11(ex, f"{cj.nome} (fold {fold})", braco, cj.metas[braco],
                              layout.e1_dir(vcfg, fold) / "model.keras",
                              layout.embeddings_path(vcfg, fold, base_nome), layout.pairs_path(cfg, cj.nome))
            av = Avaliador(cj, sementes)
            for sistema in SISTEMAS:
                if sistema not in cj.scores:
                    continue
                n_img, n_sem = imagens_sem_embedding(cj, sistema)
                # Métricas pontuais pelas mesmas funções da análise do E1 (common.evaluate_scores e a AUC exata).
                avaliacao = _evaluate(cj.scores[sistema], cj.pairs.label, alvos)
                genuino, sem = cj.pairs.label == 1, np.isnan(cj.scores[sistema])
                cont = {"n_genuinos": int(genuino.sum()), "n_impostores": int((~genuino).sum()),
                        "n_genuinos_sem_comparacao": int((genuino & sem).sum()),
                        "n_impostores_sem_comparacao": int((~genuino & sem).sum())}
                for leitura in ("reject", "omit"):
                    pont = {m: _metric_value(avaliacao, leitura, m) for m in METRICAS}
                    pontuais[(sistema, base_nome, fold, leitura)] = {**pont, **cont}
                    for metrica in METRICAS:
                        metricas_rows.append({"braco": sistema, "base": base_nome, "conjunto": cj.nome, "fold": fold,
                                              "leitura": leitura, "metrica": metrica, "valor": pont[metrica], **cont,
                                              "n_imagens": n_img, "n_imagens_sem_embedding": n_sem})
                # pares com geometria e pares que B compara (tabelas entre sensores e de posição; curvas DET)
                for nome_l, falt in (("geometria", ~cj.com_geometria), ("comum_b", np.isnan(cj.scores["B"]))):
                    falt = falt | np.isnan(cj.scores[sistema])
                    score = np.where(falt, np.nan, cj.scores[sistema]).astype(np.float32)
                    aval = _evaluate(score, cj.pairs.label, alvos)
                    pontuais[(sistema, base_nome, fold, nome_l)] = {m: _metric_value(aval, "omit", m) for m in METRICAS}
                if base_nome == "thousand":
                    for nome_l, falt in (("reject", None), ("comum_b", np.isnan(cj.scores["B"]))):
                        score = cj.scores[sistema] if falt is None else np.where(falt, np.nan, cj.scores[sistema])
                        gen, imp = biometric.split_scores(np.asarray(score, dtype=np.float32), cj.pairs.label)
                        curvas.setdefault((sistema, nome_l), []).append(
                            biometric.roc_at_fmr(gen, imp, ROC_FMR_GRID, "reject" if falt is None else "omit"))
            for leitura in ("reject", "comum"):
                a0b.setdefault((base_nome, leitura), {})[fold] = av.contraste("A0", "B", leitura)
            for nome, a, b, leituras in CONTRASTES:
                if a not in cj.scores or b not in cj.scores:
                    continue
                if c_sem_modelo_no_fold0 and nome in CONTRASTES_COM_C:  # X03, AJUSTE de 21/11/2026 (adendo 7, D12)
                    continue
                for leitura in leituras:
                    res = av.contraste(a, b, leitura)
                    resultados.setdefault((nome, base_nome, leitura), {})[fold] = res
                    guardar_replicas(bootstrap_arrays.setdefault(base_nome, {}), f"{nome}|{leitura}|fold{fold}", res)
            for braco in ("S1", "S2", "B"):
                if braco in cj.scores:
                    n_img, n_sem = imagens_sem_embedding(cj, braco)
                    contagens_s[(braco, base_nome, fold)] = {"n_imagens": n_img, "n_sem": n_sem}
            log.info("%s (fold %d): %d sistemas avaliados", cj.nome, fold, len(cj.scores))
            del av, cj

    # ---- controles de regressão de A0 e de B (antes de qualquer número novo ser gravado) ----
    if ex.perfil["is_result"]:
        controle_cr7_cr8(ex, pontuais, p["cr7_cr8"])
        agregado_a0b = {}
        for (base_nome, leitura), por_fold in a0b.items():
            modo = "independent" if base_nome == "thousand" else "joint"
            for fold, res in por_fold.items():
                agregado_a0b[(base_nome, f"fold{fold}", leitura)] = res.diff["eer"]
            if len(por_fold) == len(folds_plan):
                agg = aggregate_repetitions([por_fold[k] for k in sorted(por_fold)], sementes["ci_level"], mode=modo)
                escopo = "agregado" if base_nome == "thousand" else "media_dos_modelos"
                agregado_a0b[(base_nome, escopo, leitura)] = agg.diff["eer"]
        controle_cr9(ex, agregado_a0b, publicados_cr9(ex))
        controle_cr9_pp(ex, agregado_a0b, p["cr9_pp"])
    else:
        for nome in ("CR7", "CR8", "CR9"):
            ex.nao_se_aplica(nome, "perfil de fumaça: os números publicados são do perfil completo")

    # ---- contrastes por fold e agregados ----
    contrastes_rows: list[dict] = []
    agregados: dict[tuple, dict] = {}
    for (nome, base_nome, leitura), por_fold in sorted(resultados.items()):
        folds = sorted(por_fold)
        for metrica in METRICAS:
            for fold in folds:
                res = por_fold[fold]
                contrastes_rows.append(_linha_contraste(nome, base_nome, f"fold {fold}", leitura, metrica, res,
                                                        semente=res.meta["seed"], meta=res.meta))
        # X03, AJUSTE de 21/11/2026 (adendo 7, D5): o pulo vale só para os contrastes com o braço C (C-A0, S1-C e
        # S2-C) quando a extensão de C não foi lançada. Nos outros casos com um fold só (braço S com folds sem modelo;
        # C com a extensão lançada e só o fold de índice 0 com modelo), sai o agregado parcial da seção 4.11 com
        # k = 1, sem o intervalo t (intervalo_t4 só com os cinco folds). O corte de S2 da seção 9.4, item 3 (S2 só no
        # Fold 1, "sem agregado"), não está implementado: exige adendo, que dirá como relatar.
        if len(folds) == 1 and len(folds_plan) > 1 and nome in CONTRASTES_COM_C and not extensao_c_lancada:
            # Seção 7.7: um contraste com um fold só (o braço C não estendido) é relatado com o intervalo desse fold
            # e sem rótulo agregado.
            continue
        modo = "independent" if base_nome == "thousand" else "joint"
        # X03, AJUSTE de 22/11/2026 (adendo 11, D23): em cada métrica, só os folds em que o contraste tem par usado
        # entram no agregado (o fold sem par conta como ausente, e o agregado parcial da D5 não o conta como fold com
        # modelo); sem nenhum fold com par, a linha agregada sai "não calculado". Com par em todos os folds, um agregado
        # só, sobre os mesmos folds, como antes.
        validos = {m: [k for k in folds if not _fold_sem_par(por_fold[k], m)] for m in METRICAS}
        aggs = {ks: aggregate_repetitions([por_fold[k] for k in ks], sementes["ci_level"], mode=modo)
                for ks in dict.fromkeys(tuple(v) for v in validos.values() if v)}
        escopo = "agregado" if base_nome == "thousand" else "media_dos_modelos"
        for metrica in METRICAS:
            ks = validos[metrica]  # X03, AJUSTE de 22/11/2026 (adendo 11, D23): os folds com par usado
            if not ks:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23): nenhum fold com par usado
                linha = _linha_contraste_sem_folds(nome, base_nome, escopo, leitura, metrica,
                                                   por_fold[folds[0]].diff[metrica].n_boot,
                                                   desvio.get(base_nome) if metrica == "eer" else None)
                contrastes_rows.append(linha)
                agregados[(nome, base_nome, leitura, metrica)] = {**linha, "por_fold": {}}
                continue
            agg = aggs[tuple(ks)]  # X03, AJUSTE de 22/11/2026 (adendo 11, D23): o agregado desses folds
            # X03, AJUSTE de 22/11/2026 (adendo 11, D23): ks (os folds com par usado) no lugar de folds
            diffs = [por_fold[k].diff[metrica].estimate for k in ks]
            t4 = intervalo_t4(diffs, float(p.get("t_quatro_graus", 2.776))) if base_nome == "thousand" else (NAN, NAN)
            linha = _linha_contraste(nome, base_nome, escopo, leitura, metrica, agg, n_folds=len(ks), por_fold=diffs,
                                     ic_t4=t4, desvio_x01=desvio.get(base_nome) if metrica == "eer" else None,
                                     n_planejados=len(folds_plan),
                                     meta={"n_genuinos_usados": sum(por_fold[k].meta["n_genuinos_usados"] for k in ks),
                                           "n_impostores_usados": sum(por_fold[k].meta["n_impostores_usados"]
                                                                      for k in ks)})
            contrastes_rows.append(linha)
            agregados[(nome, base_nome, leitura, metrica)] = {**linha, "por_fold": dict(zip(ks, diffs))}
        for ks, agg in aggs.items():  # X03, AJUSTE de 22/11/2026 (adendo 11, D23): as réplicas de cada agregado
            guardar_replicas(bootstrap_arrays.setdefault(base_nome, {}), f"{nome}|{leitura}|{escopo}", agg,
                             metricas=[m for m in METRICAS if tuple(validos[m]) == ks])

    # ---- controle C (regra 4.8), entre sensores e posição entre A0 e B ----
    c_linha = linha_do_controle_c(ex, agregados, resultados, treino,
                                  registro_c=registro_c_path)  # X03, AJUSTE de 21/11/2026 (adendo 7, D15)
    # X03, AJUSTE de 21/11/2026: seção 7.7 com a regra refeita (antes de gravar qualquer saída).
    ex.provisoria = conferir_prazo_da_extensao(ex, (c_linha or {}).get("regra_manda_estender"), folds_c, provisoria,
                                               lancados_c)
    entre = entre_sensores(pontuais, bases, folds_plan)
    posicao = posicao_entre_a0_e_b(pontuais, bases, folds_plan)

    ex.tabela("treino_por_braco.csv", treino)
    ex.tabela("metricas.csv", metricas_rows)
    ex.tabela("contrastes.csv", contrastes_rows)
    ex.tabela("controle_c.csv", [c_linha] if c_linha else [])
    ex.tabela("entre_sensores.csv", entre)
    ex.tabela("posicao_entre_a0_e_b.csv", posicao)
    for base_nome, arrays in bootstrap_arrays.items():
        destino = ex.caminho_artefato(f"bootstrap_{base_nome}.npz")
        tmp = destino.with_name(destino.stem + ".tmp.npz")
        nomes = sorted(arrays)
        np.savez_compressed(tmp, nomes=np.asarray(nomes, dtype=np.str_),
                            replicas=np.vstack([arrays[n] for n in nomes]) if nomes else np.zeros((0, 0)),
                            meta=np.asarray(json.dumps({"rotulo": ex.rotulo, "sementes": sementes,
                                                        "nomes": "<contraste>|<leitura>|<fold K ou agregado>|"
                                                                 "<primeiro, segundo ou diferenca>|<métrica>"},
                                                       default=str)))
        tmp.replace(destino)

    recusadas = {b: geometria_recusada_no_x02(ex, b) for b in BASES}
    # X03, AJUSTE de 21/11/2026 (adendo 7, D6): lancados_c, para a frase de 7.9 de fold sem modelo de C
    # X03, AJUSTE de 21/11/2026 (adendo 7, D20): resultados, para o contraste S1 − C do Fold 1 na seção 7.7
    frases = montar_frases(ex, agregados, treino, c_linha, entre, posicao, pontuais, contagens_s, geos, r0, bases,
                           recusadas, lancados_c=lancados_c, resultados=resultados)
    # X03, AJUSTE de 21/11/2026: bases fora (seções 4.3 e 9.4) e frase provisória de 7.7.
    frases["bases_fora_da_avaliacao"] = [t for nome in sorted(fora_do_x03) for t in fora_do_x03[nome]]
    if ex.provisoria and c_linha:
        # X03, AJUSTE de 21/11/2026 (adendo 7, D8): o prazo por extenso na frase provisória
        frases["controle_c"] = frase_77_provisoria(c_linha["d_todos"], c_linha["d_geo"],
                                                   prazo_por_extenso(c_linha["limite_de_data_e_hora"]))
    resumo = {"etapa": "analisar", "bases": bases, "folds": folds_plan, "sementes": sementes,
              # X03, AJUSTE de 21/11/2026: bases fora pelo X02 e marca da análise provisória
              "bases_fora_da_avaliacao": fora_do_x03, "analise_provisoria": bool(ex.provisoria),

              "declaracoes": list(DECLARACOES), "frases": frases, "controle_c": c_linha,
              "parametros_efetivos": {"metricas": list(METRICAS), "limite_extensao_c_pp": 100 * float(p["limite_extensao_c"]),
                                      "prazo_extensao_c": p["prazo_extensao_c"]},
              "principais": {f"{k[0]}|{k[1]}|{k[2]}": {"diferenca": v["diferenca"], "ic_baixo": v["ic_baixo"],
                                                        "ic_alto": v["ic_alto"], "rotulo": v["rotulo"]}
                             for k, v in agregados.items() if k[3] == "eer"}}
    if figuras:
        from irisauth.experiments.e1_analysis import _vertical_average

        figuras_do_bloco(ex, {k: _vertical_average(v) for k, v in curvas.items()}, agregados, resultados)
    corpo = montar_relatorio(ex, resumo, treino, agregados, entre, posicao)
    ex.relatorio("X03: a mesma rede do sistema A sobre a íris localizada pelo open-iris", corpo,
                 especificacao=ESPECIFICACAO)
    ex.json("resumo.json", resumo)
    resumo["cr0"] = {"antes": cr0_antes, "depois": controle_cr0(ex, "depois da análise")}
    ex.finalizar({k: v for k, v in resumo.items() if k != "frases"})
    return resumo


def guardar_replicas(destino: dict, prefixo: str, res, metricas: Sequence[str] | None = None) -> None:
    """Réplicas do bootstrap de um contraste (seção 6.4): as dos dois braços e as da diferença, em cada métrica.

    X03, AJUSTE de 22/11/2026 (adendo 11, D23): ``metricas`` limita as métricas gravadas (no agregado, as métricas
    cujos folds com par usado são os desse agregado); sem ele, todas, como antes.
    """
    for grupo, nome in (("a", "primeiro"), ("b", "segundo"), ("diff", "diferenca")):
        for metrica, est in getattr(res, grupo).items():
            if metricas is not None and metrica not in metricas:  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
                continue
            destino[f"{prefixo}|{nome}|{metrica}"] = np.asarray(est.samples, dtype=np.float64)


def linha_do_controle_c(ex: base.Execucao, agregados: Mapping, resultados: Mapping,
                        treino: Sequence[Mapping], registro_c: Path | None = None) -> dict[str, Any] | None:
    """Linha de ``controle_c.csv`` na análise: a regra 4.8 refeita no Fold 1 e o que foi executado.

    X03, AJUSTE de 21/11/2026 (adendo 7, D15): ``registro_c`` é o registro da etapa controle_c lido pela análise
    (:func:`registros_das_etapas`; na provisória, o da pasta oficial); sem ele, o da pasta do bloco, como antes.
    """
    p = ex.parametros
    todos = (resultados.get(("C-A0", "thousand", "reject")) or {}).get(0)
    geo = (resultados.get(("C-A0", "thousand", "comum")) or {}).get(0)
    if todos is None or geo is None:
        return None
    t, g = todos.diff["eer"], geo.diff["eer"]
    d_todos, d_geo = t.estimate, g.estimate
    manda = regra_de_extensao(d_todos, d_geo, float(p["limite_extensao_c"]))
    folds_c = sorted(int(linha["fold"]) for linha in treino if linha["braco"] == "C")
    executada = all(k in folds_c for k in layout.folds(ex.cfg) if k != 0)
    # DESVIO DA ESPECIFICAÇÃO (leitura): gpu_livre_em é o início do primeiro segmento do treino do fold de índice 1
    # de C (model_meta.json); a especificação não diz de onde sai. Lançada depois do prazo, a extensão é marcada.
    inicio_ext = None
    if executada:
        vcfg = cfg_do_braco(ex.cfg, "C")
        meta1 = json.loads((layout.e1_dir(vcfg, 1) / "model_meta.json").read_text(encoding="utf-8"))
        inicio_ext = ((meta1.get("segments") or [{}])[0]).get("started_at")
    # X03, AJUSTE de 21/11/2026 (adendo 7, D15): o registro lido pela análise (antes, sempre o de ex.dir_bloco)
    anterior = common.read_json(registro_c if registro_c is not None else ex.dir_bloco / REGISTRO_CONTROLE_C,
                                default={}) or {}
    registrada = (anterior.get("resumo") or {}).get("decisao_registrada_em")
    if anterior and (anterior.get("resumo") or {}).get("regra_manda_estender") not in (None, manda):
        raise base.ErroExtensao("a regra 4.8 refeita na análise não dá a decisão registrada na etapa controle_c")
    fora_do_prazo = bool(inicio_ext and instante(inicio_ext) > instante(p["prazo_extensao_c"]))
    return {"fold": 0, "d_todos": d_todos, "ic_baixo": t.ci_low, "ic_alto": t.ci_high, "d_geo": d_geo,
            "ic_baixo_geo": g.ci_low, "ic_alto_geo": g.ci_high,
            "limite_pp": 100 * float(p["limite_extensao_c"]), "regra_manda_estender": manda,
            "limite_de_data_e_hora": p["prazo_extensao_c"], "gpu_livre_em": inicio_ext,
            "decisao_registrada_em": registrada, "extensao_executada": executada if manda else None,
            "extensao_lancada_depois_do_prazo": fora_do_prazo}


def geometria_recusada_no_x02(ex: base.Execucao, base_nome: str) -> int:
    """Imagens com a marca ``geometria_recusada`` no índice do X02 (seção 4.2.3), para a frase do Lamp (7.6)."""
    caminho = segcache.x02_index_path(ex.cfg, base_nome)
    if not caminho.is_file():
        return 0
    with np.load(caminho, allow_pickle=False) as d:
        if "marcas" not in d.files or "nomes_das_marcas" not in d.files:
            return 0
        nomes = [str(v) for v in d["nomes_das_marcas"]]
        if "geometria_recusada" not in nomes:
            return 0
        return int(np.asarray(d["marcas"])[:, nomes.index("geometria_recusada")].sum())


def entre_sensores(pontuais: Mapping, bases: Sequence[str], folds: Sequence[int]) -> list[dict]:
    """``entre_sensores.csv`` (QP5.1): EER no Interval e no Lamp menos a do teste do Thousand do mesmo fold."""
    saida = []
    for braco in ("A0", "S1", "S2", "C"):
        for fold in folds:
            for leitura in ("reject", "geometria"):
                t = pontuais.get((braco, "thousand", fold, leitura))
                if t is None:
                    continue
                for base_nome in bases:
                    if base_nome == "thousand":
                        continue
                    x = pontuais.get((braco, base_nome, fold, leitura))
                    if x is None:
                        continue
                    saida.append({"braco": braco, "fold": fold, "base": base_nome,
                                  "leitura": "reject" if leitura == "reject" else "pares com geometria",
                                  "eer_thousand": t["eer"], "eer_base": x["eer"],
                                  "degradacao_pp": 100.0 * (x["eer"] - t["eer"])})
    return saida


def posicao_entre_a0_e_b(pontuais: Mapping, bases: Sequence[str], folds: Sequence[int]) -> list[dict]:
    """``posicao_entre_a0_e_b.csv``: nos pares que B compara, (EER A0 − EER S) / (EER A0 − EER B), no agregado."""
    saida = []
    for braco in ("S1", "S2"):
        for base_nome in bases:
            ks = [k for k in folds if (braco, base_nome, k, "comum_b") in pontuais]
            if not ks:
                continue
            media = lambda s: float(np.mean([pontuais[(s, base_nome, k, "comum_b")]["eer"] for k in ks]))  # noqa: E731
            a0, s, b = media("A0"), media(braco), media("B")
            saida.append({"braco": braco, "base": base_nome, "eer_a0": a0, "eer_s": s, "eer_b": b,
                          "fracao": (a0 - s) / (a0 - b) if a0 != b else NAN})
    return saida


# =============================================================================
# Frases e relatório
# =============================================================================

def _ag(agregados: Mapping, nome: str, base_nome: str, leitura: str, metrica: str = "eer") -> dict | None:
    return agregados.get((nome, base_nome, leitura, metrica))


def _folds_se_parcial(ag: Mapping) -> int | None:
    """X03, AJUSTE de 21/11/2026: folds com modelo quando o agregado é parcial (rótulo da seção 4.11), senão ``None``."""
    return int(ag["n_folds"]) if "(agregado parcial" in str(ag.get("rotulo") or "") else None


def montar_frases(ex: base.Execucao, agregados: Mapping, treino: Sequence[Mapping], c_linha: Mapping | None,
                  entre: Sequence[Mapping], posicao: Sequence[Mapping], pontuais: Mapping, contagens_s: Mapping,
                  geos: Mapping, r0: Mapping, bases: Sequence[str],
                  recusadas: Mapping[str, int] | None = None, lancados_c: Sequence[int] = (),
                  resultados: Mapping | None = None) -> dict[str, Any]:
    """Frases da seção 7, avaliadas sobre valores sem arredondamento.

    X03, AJUSTE de 21/11/2026 (adendo 7, D6): ``lancados_c`` são os folds de índice 1 a 4 de C com ``train.log``; só
    eles, sem modelo, recebem a frase de 7.9 de fold sem modelo para C (:func:`_folds_sem_modelo`).
    X03, AJUSTE de 21/11/2026 (adendo 7, D12): o fold de índice 0 de C sem modelo também recebe a frase, e a seção 7.7
    traz ``FRASE_77_SEM_MODELO_C0``. D13: o número de folds das frases de 7.9 é o do perfil.
    X03, AJUSTE de 21/11/2026 (adendo 7, D18 a D22): D18, a frase de vários critérios não lidos; D19, a frase fixa de 7.4
    sem modelo de C no Fold 1; D20, ``resultados`` (os contrastes por fold, ``(contraste, base, leitura) -> {fold:
    resultado}``) dá o contraste S1 − C do Fold 1 em ``frases["s1_menos_c_fold1"]``; D21, a frase de extensão de 7.7
    com S1 sem nenhum modelo; D22, o número de folds do perfil nas frases de 7.4 a 7.6.
    X03, AJUSTE de 22/11/2026 (adendo 11, D23): com um contraste "não calculado" (sem par usado), as frases de 7.4 a 7.8
    que citariam o número e o rótulo dizem que a diferença "não pôde ser calculada: não há par em comum entre os dois
    sistemas nesse conjunto"; as frases de 7.9 não mudam.
    """
    frases: dict[str, Any] = {"declaracoes": list(DECLARACOES)}
    n_perfil = len(layout.folds(ex.cfg))  # X03, AJUSTE de 21/11/2026 (adendo 7, D13): folds do perfil, não 5 fixo
    # 7.9: treino (Fold 1 de cada braço)
    convergencia: dict[str, str | None] = {}
    frases["treino"] = []
    for braco in ("S1", "S2", "C"):
        t0 = next((t for t in treino if t["braco"] == braco and int(t["fold"]) == 0), None)
        folds_braco = {int(t["fold"]) for t in treino if t["braco"] == braco}
        if t0 is None:
            convergencia[braco] = None
            # Correção da verificação (agente de IA, 21/11/2026): sem o modelo do fold de índice 0, a frase de 7.9
            # "fold sem modelo" também vale para S1 e S2 (antes, o laço saía aqui sem escrevê-la).
            # X03, AJUSTE de 21/11/2026 (adendo 7, D6): e para C, nos folds de índice 1 a 4 lançados e sem modelo.
            # X03, AJUSTE de 21/11/2026 (adendo 7, D12): e para C no fold de índice 0 (D13: n do perfil; m = 0).
            for k in _folds_sem_modelo(ex, braco, folds_braco, lancados_c):
                frases["treino"].append(frase_79_sem_modelo(braco, k, "modelo ausente na pasta do braço",
                                                            len(folds_braco), n_perfil))
            continue
        falha = primeira_falha(t0)
        if falha is None and t0.get("g3") == "passa":
            frases["treino"].append(frase_79_atendeu(braco, r0.get(braco, NAN)))
            convergencia[braco] = None
        elif falha is not None:
            convergencia[braco] = frase_79_nao_atendeu(braco, *falha)
            frases["treino"].append(convergencia[braco])
        elif (nao_lido := criterio_nao_lido(t0)) is not None:
            # X03, AJUSTE de 21/11/2026 (adendo 7, D15): um critério não lido (G3 (b) sem R0 finito) e os demais
            # passam: a frase fixa do critério não lido, no lugar de "atendeu aos critérios"
            convergencia[braco] = None
            frases["treino"].append(frase_79_nao_lido(braco, *nao_lido))
        elif (nao_lidos := criterios_nao_lidos(t0)) is not None:
            # X03, AJUSTE de 21/11/2026 (adendo 7, D18): com mais de um critério não lido (histórico curto), uma frase
            # fixa só; com um só (G3 inteiro), a frase da D15. O motivo vem sem o parêntese aninhado (antes, "os
            # critérios do braço {b} não puderam ser lidos (não lido (n épocas)).").
            convergencia[braco] = None
            nomes, motivo = nao_lidos
            frases["treino"].append(frase_79_nao_lido(braco, nomes[0], motivo) if len(nomes) == 1
                                    else frase_79_nao_lidos(braco, nomes, motivo))
        else:
            convergencia[braco] = None
            frases["treino"].append(f"No Fold 1, os critérios do braço {braco} não puderam ser lidos ({t0.get('g3')}).")
        # X03, AJUSTE de 21/11/2026 (adendo 7, D6): também para C, nos folds de índice 1 a 4 lançados e sem modelo.
        # X03, AJUSTE de 21/11/2026 (adendo 7, D13): n_perfil no lugar do 5 fixo
        for k in _folds_sem_modelo(ex, braco, folds_braco, lancados_c):
            frases["treino"].append(frase_79_sem_modelo(braco, k, "modelo ausente na pasta do braço",
                                                        len(folds_braco), n_perfil))
    # 7.7: controle C
    estendido = bool(c_linha and c_linha.get("extensao_executada"))
    if c_linha:
        s1c = _ag(agregados, "S1-C", "thousand", "comum") if estendido else None
        # X03, AJUSTE de 21/11/2026 (adendo 7, D8): o prazo por extenso na frase "por prazo" de 7.7
        # X03, AJUSTE de 21/11/2026 (adendo 7, D11): no formato de dentro de parênteses (a data vai num parêntese)
        # X03, AJUSTE de 21/11/2026 (adendo 7, D21): s1_sem_modelo (o braço S1 sem nenhum modelo)
        frases["controle_c"] = frase_77(c_linha["d_todos"], c_linha["d_geo"], estendido,
                                        bool(c_linha["regra_manda_estender"]), s1c,
                                        prazo_por_extenso(c_linha["limite_de_data_e_hora"], entre_parenteses=True),
                                        s1_sem_modelo=not any(t["braco"] == "S1" for t in treino))
    elif 0 in layout.folds(ex.cfg) and not any(t["braco"] == "C" and int(t["fold"]) == 0 for t in treino):
        # X03, AJUSTE de 21/11/2026 (adendo 7, D12): C sem modelo no Fold 1, a frase fixa adversa
        frases["controle_c"] = FRASE_77_SEM_MODELO_C0
    # X03, AJUSTE de 21/11/2026 (adendo 7, D19 e D20): o braço C tem modelo no Fold 1 (fold de índice 0)?
    c_com_modelo_no_fold1 = any(t["braco"] == "C" and int(t["fold"]) == 0 for t in treino)
    c_sem_modelo_no_fold1 = 0 in layout.folds(ex.cfg) and not c_com_modelo_no_fold1
    if 0 in layout.folds(ex.cfg) and c_com_modelo_no_fold1:
        # X03, AJUSTE de 21/11/2026 (adendo 7, D20): o contraste S1 − C do Fold 1 com o intervalo desse fold, na
        # leitura da frase de extensão de 7.7 (pares em comum), sem rótulo agregado; sem modelo de S1 nesse fold, a
        # frase fixa. Com modelo de S1 e sem o resultado do fold (escores ausentes), nada sai.
        r_s1c = ((resultados or {}).get(("S1-C", "thousand", "comum")) or {}).get(0)
        if r_s1c is not None and _fold_sem_par(r_s1c, "eer"):  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
            frases["s1_menos_c_fold1"] = FRASE_77_S1C_FOLD1_NAO_CALCULADO
        elif r_s1c is not None:
            e_s1c = r_s1c.diff["eer"]
            frases["s1_menos_c_fold1"] = frase_77_s1c_fold1(e_s1c.estimate, e_s1c.ci_low, e_s1c.ci_high)
        elif not any(t["braco"] == "S1" and int(t["fold"]) == 0 for t in treino):
            frases["s1_menos_c_fold1"] = FRASE_77_S1C_FOLD1_SEM_S1
    # 7.4: comparação principal no Thousand
    geo_t = geos.get("thousand")
    diam = NAN
    if geo_t is not None:
        manifest = layout.load_manifest(ex.cfg, "thousand")
        rows = geo_t.rows_with_geometry
        diam = float(np.median(2.0 * geo_t.crop[rows, 2] * 150.0 / manifest["width"].astype(float).to_numpy()[rows]))
    frases["comparacao_principal"] = {}
    for braco in ("S1", "S2"):
        comum = _ag(agregados, f"{braco}-A0", "thousand", "comum")
        if comum is None:
            continue
        itens = []
        n_gen = comum.get("n_genuinos_usados") or 0
        # X03, AJUSTE de 22/11/2026 (adendo 11, D23): a contagem fica vazia (None) no contraste "não calculado"
        k_neg = int(comum["n_folds_abaixo_de_zero"] or 0)
        rot = comum["rotulo"].split(" (")[0]
        # X03, AJUSTE de 21/11/2026 (adendo 7, D22): n_perfil, o número de folds do perfil
        f1 = frase_74_comum(braco, rot, comum["estimativa_primeiro"], comum["estimativa_segundo"], comum["diferenca"],
                            comum["ic_baixo"], comum["ic_alto"], k_neg, n_gen,
                            n_folds=_folds_se_parcial(comum), n_perfil=n_perfil)  # X03, AJUSTE de 21/11/2026: 4.11
        itens += ordenar_frases_com_convergencia(f1, rot, convergencia.get(braco))
        itens.append(segue_sempre_74(diam))
        if not estendido and c_linha and abs(float(comum["diferenca"])) < float(ex.parametros["limite_extensao_c"]):
            itens.append(frase_74_abaixo_do_limite(c_linha["d_geo"]))
        elif (not c_linha and c_sem_modelo_no_fold1
              and abs(float(comum["diferenca"])) < float(ex.parametros["limite_extensao_c"])):
            # X03, AJUSTE de 21/11/2026 (adendo 7, D19): C sem modelo no Fold 1, a frase fixa no lugar da condicional,
            # nos mesmos casos (C não estendido e |D| < 0,30 p.p.)
            itens.append(FRASE_74_SEM_MODELO_C0)
        rej = _ag(agregados, f"{braco}-A0", "thousand", "reject")
        if rej is not None:
            gen = [pontuais[(braco, "thousand", k, "reject")] for k in rej["por_fold"]]
            # X03, AJUSTE de 22/11/2026 (adendo 11, D23): sem fold com par usado (contraste "não calculado"), sem média
            prop = float(np.mean([g["n_genuinos_sem_comparacao"] / g["n_genuinos"] for g in gen])) if gen else NAN
            # X03, AJUSTE de 21/11/2026 (adendo 7, D14): n_folds, para o início "No único fold com modelo," com k = 1
            # X03, AJUSTE de 21/11/2026 (adendo 7, D22): n_perfil
            itens.append(frase_74_reject(braco, rej["rotulo"].split(" (")[0], rej["estimativa_primeiro"],
                                         rej["estimativa_segundo"], rej["diferenca"], rej["ic_baixo"], rej["ic_alto"],
                                         prop, n_folds=_folds_se_parcial(rej), n_perfil=n_perfil))
        om = _ag(agregados, f"{braco}-A0", "thousand", "omit")
        if om is not None:
            itens.append(frase_74_omit(braco, om["estimativa_primeiro"], om["estimativa_segundo"],
                                       nao_calculado=contraste_nao_calculado(om)))  # X03, AJUSTE de 22/11/2026 (D23)
        frases["comparacao_principal"][braco] = itens
    # 7.5: S2 − S1
    s21 = _ag(agregados, "S2-S1", "thousand", "comum")
    if s21 is not None:
        # X03, AJUSTE de 21/11/2026 (adendo 7, D22): n_perfil, o número de folds do perfil
        frases["s2_menos_s1"] = frase_75(s21["rotulo"].split(" (")[0], s21["estimativa_segundo"],
                                         s21["estimativa_primeiro"], s21["diferenca"], s21["ic_baixo"], s21["ic_alto"],
                                         # X03, AJUSTE de 22/11/2026 (adendo 11, D23): vazia no "não calculado"
                                         int(s21["n_folds_acima_de_zero"] or 0),
                                         n_folds=_folds_se_parcial(s21),  # X03, AJUSTE de 21/11/2026: seção 4.11
                                         n_perfil=n_perfil)
    # 7.6: S − B
    frases["s_menos_b"] = {}
    pos = {(l["braco"], l["base"]): l for l in posicao}
    for braco in ("S1", "S2"):
        comum = _ag(agregados, f"{braco}-B", "thousand", "comum")
        if comum is None:
            continue
        pl = pos.get((braco, "thousand"), {})
        z = (pl.get("eer_a0", NAN) - pl.get("eer_b", NAN)) if pl else NAN
        # X03, AJUSTE de 21/11/2026 (adendo 7, D22): n_perfil, o número de folds do perfil
        itens = [frase_76(braco, comum["rotulo"].split(" (")[0], comum["estimativa_primeiro"],
                          comum["estimativa_segundo"], comum["diferenca"], comum["ic_baixo"], comum["ic_alto"], z,
                          pl.get("fracao", NAN),
                          n_folds=_folds_se_parcial(comum),  # X03, AJUSTE de 21/11/2026: seção 4.11
                          n_perfil=n_perfil)]
        rej = _ag(agregados, f"{braco}-B", "thousand", "reject")
        if rej is not None and contraste_nao_calculado(rej):  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
            itens.append(frase_76_reject(NAN, NAN, NAN, NAN, NAN, nao_calculado=True))
        elif rej is not None:
            ks = list(rej["por_fold"])
            p1 = float(np.mean([pontuais[(braco, "thousand", k, "reject")]["n_genuinos_sem_comparacao"]
                                / pontuais[(braco, "thousand", k, "reject")]["n_genuinos"] for k in ks]))
            p2 = float(np.mean([pontuais[("B", "thousand", k, "reject")]["n_genuinos_sem_comparacao"]
                                / pontuais[("B", "thousand", k, "reject")]["n_genuinos"] for k in ks]))
            itens.append(frase_76_reject(p1, p2, rej["diferenca"], rej["ic_baixo"], rej["ic_alto"]))
        frases["s_menos_b"][braco] = itens
    # 7.8: Interval e Lamp
    frases["entre_sensores"] = {}
    for base_nome in [b for b in bases if b != "thousand"]:
        for braco in ("S1", "S2"):
            comum = _ag(agregados, f"{braco}-A0", base_nome, "comum")
            if comum is None:
                continue
            q = [l for l in entre if l["braco"] == braco and l["base"] == base_nome and l["leitura"] != "reject"]
            # X03, AJUSTE de 21/11/2026 (adendo 7): q_A0 só nos folds em que o braço tem modelo (os do agregado,
            # comparação pareada com q_S); sem agregado parcial, são os cinco, e a lista não muda.
            qa = [l for l in entre if l["braco"] == "A0" and l["base"] == base_nome and l["leitura"] != "reject"
                  and l["fold"] in comum["por_fold"]]
            q_s = float(np.mean([l["degradacao_pp"] for l in q])) / 100.0 if q else NAN
            q_a0 = float(np.mean([l["degradacao_pp"] for l in qa])) / 100.0 if qa else NAN
            r = (float(np.mean([l["eer_base"] for l in q])) / float(np.mean([l["eer_thousand"] for l in q]))
                 if q and np.mean([l["eer_thousand"] for l in q]) > 0 else NAN)
            sb = _ag(agregados, f"{braco}-B", base_nome, "comum") or {}
            rot = comum["rotulo"].split(" (")[0]
            # X03, AJUSTE de 22/11/2026 (adendo 11, D23): a contagem vazia (None) no "não calculado" e o rótulo do
            # contraste com o open-iris na mesma base (nao_calculado_b)
            f78 = frase_78(braco, base_nome, rot, comum["estimativa_primeiro"], comum["estimativa_segundo"],
                           comum["diferenca"], comum["ic_baixo"], comum["ic_alto"],
                           int(comum["n_folds_abaixo_de_zero"] or 0),
                           q_s, q_a0, r, sb.get("diferenca", NAN), sb.get("ic_baixo", NAN), sb.get("ic_alto", NAN),
                           n_folds=_folds_se_parcial(comum),  # X03, AJUSTE de 21/11/2026 (adendo 7): seção 4.11
                           nao_calculado_b=contraste_nao_calculado(sb))
            itens = ordenar_frases_com_convergencia(f78, rot, convergencia.get(braco))
            if base_nome == "lamp":
                # 7.6 (reject, Lamp) e 7.2, item 5: imagens sem comparação nos dois sistemas (o conjunto de pares é o
                # mesmo para os cinco modelos; a contagem é a do primeiro modelo avaliado).
                sem_s = [v["n_sem"] for (b_, bn, _k), v in sorted(contagens_s.items()) if b_ == braco and bn == "lamp"]
                sem_b = [v["n_sem"] for (b_, bn, _k), v in sorted(contagens_s.items()) if b_ == "B" and bn == "lamp"]
                rej = _ag(agregados, f"{braco}-B", "lamp", "reject")
                if rej is not None and contraste_nao_calculado(rej):  # X03, AJUSTE de 22/11/2026 (adendo 11, D23)
                    itens.append(frase_76_reject(NAN, NAN, NAN, NAN, NAN, nao_calculado=True))
                elif rej is not None:
                    ks = list(rej["por_fold"])
                    p1 = float(np.mean([pontuais[(braco, "lamp", k, "reject")]["n_genuinos_sem_comparacao"]
                                        / pontuais[(braco, "lamp", k, "reject")]["n_genuinos"] for k in ks]))
                    p2 = float(np.mean([pontuais[("B", "lamp", k, "reject")]["n_genuinos_sem_comparacao"]
                                        / pontuais[("B", "lamp", k, "reject")]["n_genuinos"] for k in ks]))
                    itens.append(frase_76_reject(p1, p2, rej["diferenca"], rej["ic_baixo"], rej["ic_alto"]))
                if sem_s and sem_b:
                    itens.append(frase_76_lamp(sem_s[0], sem_b[0], int((recusadas or {}).get("lamp", 0))))
            frases["entre_sensores"][f"{braco}|{base_nome}"] = itens
        if base_nome == "lamp" and any(k.endswith("|lamp") for k in frases["entre_sensores"]):
            # 7.8, Lamp: segue também a frase do item 5 de 7.2 (uma vez, para os dois braços).
            from irisauth.experiments.a1 import x02_geometria

            frases["entre_sensores"]["lamp|geometria_recusada"] = [
                x02_geometria.frase_geometria_recusada(recusadas or {})]
    if geos:
        n = sum(int(g.has_geometry.sum()) for g in geos.values())
        k = sum(int((~g.decod_equal[g.rows_with_geometry]).sum()) for g in geos.values())
        frases["decodificacao"] = frase_72_decodificacao(n, k)
    return frases


def figuras_do_bloco(ex: base.Execucao, curvas: Mapping, agregados: Mapping, resultados: Mapping) -> list[Path]:
    """``fig_x03_det_thousand.png`` e ``fig_x03_contrastes.png``, com "EXTENSÃO, post hoc" no título e na legenda.

    DESVIO DA ESPECIFICAÇÃO (leitura): "curvas DET agregadas" são a média vertical das curvas dos folds na grade de
    FMR da análise do E1 (``ROC_FMR_GRID``, ``_vertical_average``), e o painel de pares em comum usa os pares que B
    compara (os únicos em que os quatro sistemas têm escore).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    saidas = []
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.8))
    for eixo, leitura in zip(eixos, ("reject", "comum_b")):
        for sistema, cor in (("A0", "#1f77b4"), ("B", "#d62728"), ("S1", "#2ca02c"), ("S2", "#9467bd")):
            c = curvas.get((sistema, leitura))
            if not c:
                continue
            fmr = np.clip(c["fmr"], 1e-6, 1 - 1e-6)
            fnmr = np.clip(1.0 - c["tmr"], 1e-6, 1 - 1e-6)
            eixo.plot(norm.ppf(fmr), norm.ppf(fnmr), label=sistema, color=cor)
        ticks = [1e-4, 1e-3, 1e-2, 0.1, 0.5]
        eixo.set_xticks(norm.ppf(ticks))
        eixo.set_xticklabels([f"{100 * t:g}%" for t in ticks])
        eixo.set_yticks(norm.ppf(ticks))
        eixo.set_yticklabels([f"{100 * t:g}%" for t in ticks])
        eixo.set_xlabel("FMR")
        eixo.set_ylabel("FNMR")
        eixo.set_title("reject" if leitura == "reject" else "pares que B compara")
        eixo.legend()
    fig.suptitle(ex.legenda("X03: curvas DET médias dos folds no teste do Thousand"))
    saidas.append(ex.figura(fig, "fig_x03_det_thousand.png"))
    plt.close(fig)
    fig, eixo = plt.subplots(figsize=(10, 5))
    nomes = [n for n, *_ in CONTRASTES]
    y = 0
    rotulos = []
    for nome in nomes:
        for leitura in ("comum", "reject"):
            ag = agregados.get((nome, "thousand", leitura, "eer"))
            if ag is None:
                continue
            res = resultados[(nome, "thousand", leitura)]
            for k, r in res.items():
                e = r.diff["eer"]
                eixo.errorbar(100 * e.estimate, y, xerr=[[100 * (e.estimate - e.ci_low)], [100 * (e.ci_high - e.estimate)]],
                              fmt="o", color="#888888", markersize=3)
            eixo.errorbar(100 * ag["diferenca"], y, xerr=[[100 * (ag["diferenca"] - ag["ic_baixo"])],
                                                          [100 * (ag["ic_alto"] - ag["diferenca"])]],
                          fmt="s", color="black")
            rotulos.append(f"{nome} ({leitura})")
            y += 1
    eixo.axvline(0, color="#444444", lw=0.8)
    eixo.set_yticks(range(len(rotulos)))
    eixo.set_yticklabels(rotulos)
    eixo.set_xlabel("diferença de EER (p.p.), primeiro menos segundo")
    eixo.set_title(ex.legenda("X03: contrastes de EER por fold (cinza) e agregado (preto), IC de 95%"))
    saidas.append(ex.figura(fig, "fig_x03_contrastes.png"))
    plt.close(fig)
    return saidas


def montar_relatorio(ex: base.Execucao, resumo: Mapping, treino: Sequence[Mapping], agregados: Mapping,
                     entre: Sequence[Mapping], posicao: Sequence[Mapping]) -> str:
    fr = resumo["frases"]
    partes = ["## 1. O que este bloco é", "",
              "A mesma CNN do sistema A, com a mesma receita, as mesmas partições e os mesmos pares do E1, sobre a íris "
              "localizada pelo open-iris: S1 (recorte), S2 (recorte mascarado) e o controle C (olho inteiro, treinado "
              "só com as imagens que têm geometria). Comparação com A0 e B registrados. Toda frase sobre S1 ou S2 vem "
              "com as quatro declarações abaixo.", ""]
    partes += [f"{i}. {t}" for i, t in enumerate(DECLARACOES, 1)] + [""]
    # X03, AJUSTE de 21/11/2026: marca da análise provisória (seção 7.7) e bases fora pelo X02 (seções 4.3 e 9.4).
    if resumo.get("analise_provisoria"):
        # X03, AJUSTE de 21/11/2026 (adendo 7, D8): o prazo por extenso
        # X03, AJUSTE de 21/11/2026 (adendo 7, D11): no formato de dentro de parênteses
        prazo = prazo_por_extenso((resumo.get("parametros_efetivos") or {}).get("prazo_extensao_c"),
                                  entre_parenteses=True)
        partes = [f"**{ROTULO_PROVISORIA}.** A regra 4.8 mandou estender o braço C e os folds de índice 1 a 4 de C não "
                  f"estão todos treinados (data e hora fixadas antes para lançar a extensão: {prazo}). Nenhum "
                  "número ou frase deste relatório é a leitura final do bloco.", "", *partes]
    if fr.get("bases_fora_da_avaliacao"):
        partes += ["**Bases fora da avaliação.**", ""] + [f"- {t}" for t in fr["bases_fora_da_avaliacao"]] + [""]
    if fr.get("decodificacao"):
        partes += ["## 2. Cache segmentado", "", fr["decodificacao"], ""]
    partes += ["## 3. Treino dos braços (seção 7.9)", ""] + [f"- {t}" for t in fr.get("treino", [])] + [""]
    partes += [ex.tabela_md(["Braço", "Fold", "Imagens de treino", "Épocas", "Melhor época", "Parada", "EER val.", "G1",
                             "G2", "G3"],
                            [[t["braco"], t["fold_rotulo"], t["n_imagens_treino"], t["epocas"], t["melhor_epoca"],
                              t["stop_reason"], _dec(t["val_eer"], 4), t.get("g1"), t.get("g2"), t.get("g3")]
                             for t in treino], "Treino por braço e por fold"), ""]
    partes += ["## 4. Comparação principal no Thousand (seção 7.4)", ""]
    for braco, itens in (fr.get("comparacao_principal") or {}).items():
        partes += [f"### {braco}", ""] + [f"- {t}" for t in itens] + [""]
    # X03, AJUSTE de 22/11/2026 (adendo 11, D23): no contraste "não calculado", a coluna dos folds abaixo de zero sai
    # "n/d" (a contagem fica vazia)
    tabela = [[k[0], nome_da_base(k[1]), k[2], _pp(v["diferenca"], sinal=True), f"[{_pp(v['ic_baixo'])}; {_pp(v['ic_alto'])}]",
               v["rotulo"], common.MISSING if contraste_nao_calculado(v) else f"{v['n_folds_abaixo_de_zero']}/{v['n_folds']}"]
              for k, v in sorted(agregados.items()) if k[3] == "eer"]
    partes += [ex.tabela_md(["Contraste", "Base", "Leitura", "Diferença (p.p.)", "IC 95%", "Rótulo", "Folds < 0"], tabela,
                            "Contrastes de EER, agregado no Thousand e média dos modelos no Interval e no Lamp"), ""]
    if fr.get("s2_menos_s1"):
        partes += ["## 5. S2 − S1 (seção 7.5)", "", fr["s2_menos_s1"], ""]
    if fr.get("s_menos_b"):
        partes += ["## 6. S1 − B e S2 − B (seção 7.6)", ""]
        for braco, itens in fr["s_menos_b"].items():
            partes += [f"- {t}" for t in itens]
        partes += [""]
    # X03, AJUSTE de 21/11/2026 (adendo 7, D20): a seção sai também só com o contraste S1 − C do Fold 1, que vem depois
    # da frase de 7.7 (sem s1_menos_c_fold1, a seção é a de antes)
    if fr.get("controle_c") or fr.get("s1_menos_c_fold1"):
        partes += ["## 7. Controle C (seção 7.7)", ""] + ([fr["controle_c"], ""] if fr.get("controle_c") else [])
        if fr.get("s1_menos_c_fold1"):  # X03, AJUSTE de 21/11/2026 (adendo 7, D20)
            partes += [fr["s1_menos_c_fold1"], ""]
        # Correção da verificação (agente de IA, 21/11/2026): seção 4.8, "a decisão é registrada com data e hora no
        # relatório" (antes ficava só em controle_c.csv e em resumo.json).
        c = resumo.get("controle_c") or {}
        # X03, AJUSTE de 21/11/2026 (adendo 7, D8): o prazo por extenso (controle_c.csv mantém o valor ISO)
        # X03, AJUSTE de 21/11/2026 (adendo 7, D11): no formato de dentro de parênteses
        # X03, AJUSTE de 21/11/2026 (adendo 7, D12): sem a linha do controle C (fold de índice 0 de C sem modelo), não
        # há decisão da regra 4.8 a registrar; a seção traz só a frase fixa adversa
        if c:
            partes += [f"Decisão da regra 4.8 registrada em {c.get('decisao_registrada_em') or common.MISSING} (a regra "
                       f"{'manda' if c.get('regra_manda_estender') else 'não manda'} estender; data e hora limite para "
                       f"lançar a extensão: {prazo_por_extenso(c.get('limite_de_data_e_hora'), entre_parenteses=True)}).",
                       ""]
    if fr.get("entre_sensores"):
        partes += ["## 8. Interval e Lamp (seção 7.8)", ""]
        for chave, itens in fr["entre_sensores"].items():
            partes += [f"- {t}" for t in itens]
        partes += [""]
    if posicao:
        partes += [ex.tabela_md(["Braço", "Base", "EER A0", "EER S", "EER B", "Fração"],
                                [[l["braco"], nome_da_base(l["base"]), _pct(l["eer_a0"]), _pct(l["eer_s"]), _pct(l["eer_b"]),
                                  _dec(l["fracao"])] for l in posicao],
                                "Posição entre A0 e B nos pares que B compara (razão de estimativas pontuais, sem "
                                "intervalo)"), ""]
    # X03, AJUSTE de 21/11/2026 (adendo 7, D7): com algum agregado parcial (seção 4.11), INCERTEZA_PARCIAL entra depois
    # do item do intervalo t; sem agregado parcial, a lista é a de antes.
    incerteza = list(INCERTEZA)
    if any("(agregado parcial" in str(v.get("rotulo") or "") for v in agregados.values()):
        # X03, AJUSTE de 21/11/2026 (adendo 7, D13): o número de folds do perfil (5 no perfil completo)
        incerteza.insert(2, incerteza_parcial(len(layout.folds(ex.cfg))))
    partes += ["## 9. Incerteza", ""] + [f"- {t}" for t in incerteza] + [""]
    partes += ["## O que este bloco não permite concluir", ""] + [f"- {t}" for t in NAO_PERMITE] + [""]
    corpo = "\n".join(str(x) for x in partes)
    conferir_palavras(corpo)
    return corpo


# =============================================================================
# Linha de comando
# =============================================================================

def criar_parser():
    parser = base.criar_parser(BLOCO, DESCRICAO)
    parser.add_argument("--etapa", required=True, choices=ETAPAS,
                        help="r0 (antes do primeiro treino), controle_c (depois da avaliação do fold 0 de C) ou analisar")
    # DESVIO DA ESPECIFICAÇÃO: --sem-figuras não está na especificação; é recusada no perfil completo.
    parser.add_argument("--sem-figuras", action="store_true", help="só na fumaça e nos testes: não desenha as figuras")
    # X03, AJUSTE de 21/11/2026 (DESVIO DA ESPECIFICAÇÃO: opção que a especificação não lista; seção 7.7).
    parser.add_argument("--analise-provisoria", action="store_true",
                        help="só com --etapa analisar e --rascunho: análise provisória antes do prazo da extensão do "
                             "braço C (seção 4.8); todo o relatório e toda tabela levam ANÁLISE PROVISÓRIA")
    return parser


@cli_errors
def main(argv: list[str] | None = None) -> int:
    args = criar_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    # Correção da verificação (agente de IA, 21/11/2026): seção 6.1, nada é gravado em results/full/. Com
    # --config configs/full.yaml, a Execucao criaria results/full/x03_segmentacao/ antes de qualquer outra recusa.
    proibida = (Path(cfg.project_root) / "results" / "full").resolve()
    resultados = Path(cfg.paths.results).resolve()
    if resultados == proibida or proibida in resultados.parents:
        raise base.ErroExtensao(f"o X03 roda com o perfil paralelo (configs/a1.yaml): {resultados} fica em results/full, "
                                "onde nada é gravado (seção 6.1 da especificação)")
    p = parametros(cfg)
    if bool(common.profile_info(cfg)["is_result"]):
        conferir_travas_x03(cfg)  # recusa no perfil completo, inclusive em rascunho, sem a especificação fixada
        if args.sem_figuras:
            raise base.ErroExtensao("--sem-figuras é só da fumaça e dos testes")
    # X03, AJUSTE de 21/11/2026: a análise provisória (seção 7.7) nunca grava na pasta oficial do bloco.
    if args.analise_provisoria and (args.etapa != "analisar" or args.rascunho is None):
        raise base.ErroExtensao("--analise-provisoria só vale com --etapa analisar e --rascunho <pasta>: a análise "
                                "provisória nunca grava em results/a1/x03_segmentacao")
    ex = ExecucaoX03(cfg, p, args.rascunho, args.etapa)
    try:
        if args.etapa == "r0":
            etapa_r0(ex)
        elif args.etapa == "controle_c":
            etapa_controle_c(ex)
        else:
            etapa_analisar(ex, figuras=not args.sem_figuras,
                           provisoria=args.analise_provisoria)  # X03, AJUSTE de 21/11/2026
    except base.ControleDeRegressaoFalhou:
        raise
    except Exception as exc:
        if not ex._finalizada:
            ex.falhar(f"{type(exc).__name__}: {exc}")
        raise
    print(f"saída: {ex.dir_saida}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
