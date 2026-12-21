# Análises post hoc do experimento E1

Este guia descreve o código das análises feitas **depois** de conhecidos os resultados principais do
E1 (sistema A, rede sem segmentação, contra sistema B, open-iris 1.11.2). Nenhuma delas muda a decisão
planejada, nenhuma correção de multiplicidade é adotada e todas são descritivas. O módulo
`decisao_robustez` mostra a regra de Bonferroni como alternativa e inclui, além do E1, as decisões do E2.

*Code of the post hoc analyses of experiment E1. All of them were defined after the main results were
known. None changes the planned decision.*

## O que cada módulo faz

Em `src/irisauth/experiments/complementar/` (parâmetros em `configs/complementar.yaml`):

| Módulo | Análise |
|---|---|
| `e1_falhas` | origem das falhas do open-iris, a partir das exceções gravadas, e erros de A nas mesmas imagens |
| `openiris_variantes` | duas variantes do open-iris: sem validadores de qualidade e com o maior contorno de cada classe |
| `e1_alcance` | FNMR ao longo da curva de operação, em FMR de 1% a 0,01%, nas duas contagens de falha |
| `decisao_robustez` | dependência dos rótulos em relação à margem, ao nível, ao tipo de intervalo e às réplicas |
| `e1_uso` | impostores do mesmo lado e políticas de tentativa (simulação) |
| `e1_construto` | o que o vetor de A codifica, inclusive a semelhança entre os olhos da mesma pessoa |
| `e1_oclusao` | EER de A com a íris, ou uma área igual fora dela, coberta |
| `e1_sensores_modelos` | comparação entre sensores e variação entre modelos |

Em `src/irisauth/experiments/a1/`:

| Módulo | Análise | Parâmetros |
|---|---|---|
| `x01_replicas` | dois treinos adicionais de A por fold, com outras sementes | `configs/extensao_a1.yaml` |
| `x02_geometria` | geometria da íris extraída pelo open-iris | `configs/extensao_a1.yaml` |
| `x03_segmentacao` | a mesma rede treinada no recorte da íris, com e sem o entorno | `configs/extensao_a1.yaml` |
| `x07_comparadores` | HDBIF e ArcIris nos mesmos pares | `configs/a1_x07_comparadores.yaml` |
| `x08_osiris` | OSIRIS 4.1 nos mesmos pares, em contêiner sem rede | `configs/a1_x08_osiris.yaml` |
| `x09_bases_externas` | A e B, sem novo treino, em UTIRIS (infravermelho) e CUST-Iris | `configs/a1_x09_bases_externas.yaml` |

As variantes de treino ficam em `configs/variants/a1/`. O comando de cada módulo está na docstring dele.

## O que não está aqui

- **Imagens e dados derivados delas**: nenhuma imagem, lista de arquivos, vetor, escore ou tabela por imagem.
  Os arquivos de parâmetros trazem valores agregados da pesquisa, usados como controle de regressão.
  As bases têm de ser obtidas com os responsáveis por elas.
- **Código e pesos de terceiros**: HDBIF, ArcIris e OSIRIS não são redistribuídos. Os módulos
  `x07_casador_hdbif` e `x08_casador_osiris` são implementações próprias, em numpy, das regras de
  comparação desses sistemas. As versões exigidas estão nos arquivos de parâmetros, com SHA-256.
- **Planos de análise**: os documentos `docs/registros/...` citados no código, as cópias congeladas com
  hash e o segundo programa de conferência não foram publicados. Podem ser pedidos aos autores.

## Consequências para quem executa

- Os módulos `x01`, `x02`, `x03`, `x07`, `x08` e `x09` conferem, antes da execução oficial, o SHA-256 do
  plano de análise. Sem o plano, eles param com uma mensagem de erro. É uma trava de procedência, e não
  deve ser contornada para apresentar números como os da pesquisa.
- `openiris_variantes` (etapa `extrair`) e `e1_falhas` também leem registros não publicados e param sem eles.
- Todos partem dos artefatos do E1 (modelos, códigos do open-iris e escores), que precisam ser gerados
  antes com `make full-train`, `make full-e1` e `make full-analysis`; `decisao_robustez` e `e1_uso` leem também
  os do E2 (`make full-e2`). Os controles comparam as entradas com os valores e os hashes da pesquisa, de modo que
  devem parar com modelos treinados de novo.
- Os testes usam dados fabricados. Os que leem os planos são pulados quando eles não existem:

```bash
.venv/bin/python -m pytest tests/test_complementar_*.py tests/test_a1_*.py tests/test_extensao_*.py
```

## Mudanças em relação ao código executado

Os cálculos são os mesmos. Mudaram apenas: textos de relatório que citavam papéis de pessoas, caminhos
locais e notas internas em comentários, a retirada das seções de outros experimentos em `configs/complementar.yaml` e a
retirada de identificadores de imagens reais (com isso, dois controles de conferência de linhas ficam
desligados em `x02_geometria` e `x09_bases_externas`) e, nos testes, nomes e parâmetros fabricados e a marca
de "pulado" quando faltam os planos. Por isso os SHA-256 desses arquivos diferem dos
registrados nas execuções.

O cache da rede sobre a íris localizada é montado com `python -m irisauth.data.segcache --config configs/a1.yaml`.

O código foi escrito com assistência de IA generativa, sob direção dos autores.
