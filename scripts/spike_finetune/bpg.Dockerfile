FROM python:3.11-slim AS bpg
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake libpng-dev libjpeg-dev curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN curl -fsSL https://bellard.org/bpg/libbpg-0.9.8.tar.gz -o libbpg.tgz \
 && echo "c0788e23bdf1a7d36cb4424ccb2fae4c7789ac94949563c4ad0e2569d3bf0095  libbpg.tgz" | sha256sum -c - \
 && tar xzf libbpg.tgz
WORKDIR /src/libbpg-0.9.8
RUN sed -i "1i #include <string.h>\n#include <strings.h>" bpgdec.c bpgenc.c \
 && sed -i "/Yasm 1.2.0 or later must be installed/d" x265/source/CMakeLists.txt \
 && make -j4 USE_BPGVIEW= > /dev/null && make install USE_BPGVIEW= > /dev/null
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libpng16-16t64 libjpeg62-turbo && rm -rf /var/lib/apt/lists/* || \
    (apt-get update && apt-get install -y --no-install-recommends libpng16-16 libjpeg62-turbo && rm -rf /var/lib/apt/lists/*)
COPY --from=bpg /usr/local/bin/bpgenc /usr/local/bin/bpgdec /usr/local/bin/
RUN pip install -q pillow numpy
