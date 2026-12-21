# Bloco X08 da extensão experimental post hoc de 20/11/2026 [EXTENSÃO, post hoc]: imagem local osiris-x08 com o
# OSIRIS v4.1 compilado contra o OpenCV 2.4 do Ubuntu 16.04, para linux/arm64.
#
# Especificação fixada: docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md, seção 4.11. É um plano
# de análise fixado em cópia local com hash antes dos escores (novos), sem registro externo. Escrito por um agente de
# IA em 27/11/2026. Fica em configs/ para entrar na cópia congelada (scripts/freeze_code.sh).
#
# Contexto da construção: a pasta externa com os fontes, ../terceiros/osiris/codigo/ (item X1, conferido
# pelo módulo x08_osiris antes da construção). Só src/ entra na imagem; os parâmetros (data/process.ini e
# data/OsirisParam/) são postos pelo módulo na pasta de trabalho de cada execução.
#
# A rede só é usada aqui (imagem base, já na máquina desde 20/11/2026, e os pacotes do item X3). Nenhuma correção no
# código-fonte. A compilação é a regra do src/makefile:
#   g++ OsiMain.cpp OsiManager.cpp OsiEye.cpp OsiProcessings.cpp OsiCircle.cpp -o osiris $(pkg-config opencv --cflags --libs)
# Se ela falhar com o OpenCV 2.4.9.1, o X08 não roda (a contingência X5, ubuntu:18.04, não está autorizada).
#
# O resumo da imagem base é o do registro de chegada (downloads/chegada_docker.json, item ubuntu:16.04,
# linux/arm64/v8); o módulo confere que esta linha FROM traz esse resumo antes de construir.
FROM --platform=linux/arm64 ubuntu:16.04@sha256:1f1a2d56de1d604801a9671f301190704c25d604a416f59e03c04f5c6ffee0d6

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential pkg-config libopencv-dev=2.4.9.1+dfsg-1.5ubuntu1.1 \
 && rm -rf /var/lib/apt/lists/*

COPY src/ /osiris/src/

RUN cd /osiris/src \
 && g++ OsiMain.cpp OsiManager.cpp OsiEye.cpp OsiProcessings.cpp OsiCircle.cpp -o osiris $(pkg-config opencv --cflags --libs) \
 && mv osiris /osiris/osiris \
 && pkg-config --modversion opencv > /osiris/opencv_versao.txt \
 && dpkg-query -W -f='${Package}\t${Version}\t${Architecture}\n' | LC_ALL=C sort > /osiris/pacotes.txt \
 && sha256sum /osiris/osiris > /osiris/osiris.sha256

WORKDIR /trabalho
