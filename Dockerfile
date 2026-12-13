# Image de la plateforme aidge-train (PyTorch CPU par défaut) : banc d'essai, entraînement, worker
# Plateforme (app + worker, image CUDA aidge-in-space:gpu) : docker compose up --build   puis http://localhost:7860
# PC sans carte NVIDIA : utiliser le venv (scripts/setup_venv.ps1), le worker de docker-compose.yml réserve le GPU
# Serveur : images publiées par la CI sur GHCR, voir docs/deploiement.md
# Étape de compilation de BPG (codec de référence HEVC intra, bpgenc / bpgdec) : archive épinglée par SHA-256,
# deux correctifs pour gcc 14 (includes manquants) et CMake 3.31 (test Yasm de x265). Seuls les deux binaires
# passent dans l'image finale ; ils servent au banc d'essai du fine-tuning (voir docs/conception_finetuning.md).
FROM python:3.11-slim AS bpg
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake libpng-dev libjpeg-dev curl ca-certificates \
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

# Index PyTorch : version CPU par défaut du Dockerfile (image ~4 fois plus légère que la version CUDA).
# docker-compose.yml le fixe à https://download.pytorch.org/whl/cu126 (image CUDA) pour la plateforme ;
# la CI construit l'image CPU (tests) et les deux variantes publiées sur GHCR.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

# NUMBA_CACHE_DIR : noyaux compilés du codeur arithmétique (aidge_in_space/entropy.py), dans ~/.cache
# (inscriptible par aidge, volume nommé en production) plutôt qu'à côté du code, monté depuis l'hôte en local.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NUMBA_CACHE_DIR=/home/aidge/.cache/numba

# g++ compile et vérifie les exports C de l'onglet Optimisation Aidge (sans CMake : voir aidge_in_space/optim/export.py)
# libpng et libjpeg : bibliothèques d'exécution de bpgenc / bpgdec (noms de paquets selon la version de Debian)
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ libjpeg62-turbo \
 && (apt-get install -y --no-install-recommends libpng16-16t64 || apt-get install -y --no-install-recommends libpng16-16) \
 && rm -rf /var/lib/apt/lists/*
COPY --from=bpg /usr/local/bin/bpgenc /usr/local/bin/bpgdec /usr/local/bin/

COPY requirements.txt /tmp/requirements.txt
# Incluse par requirements.txt (-r rag/requirements.txt, chemin relatif à celui-ci)
COPY rag/requirements.txt /tmp/rag/requirements.txt
RUN pip install torch --index-url "${TORCH_INDEX}" \
 && pip install -r /tmp/requirements.txt

# Utilisateur non root. Un volume nommé neuf hérite du propriétaire du dossier qu'il recouvre, d'où
# les dossiers créés et attribués ici : /runs (base SQLite et journaux des entraînements), data/ et
# outputs/ (volumes du déploiement serveur), ~/.cache (poids pré-entraînés téléchargés).
RUN useradd --create-home --uid 1000 aidge \
 && mkdir -p /runs /workspace/data /workspace/outputs /home/aidge/.cache \
 && chown -R aidge:aidge /runs /workspace /home/aidge/.cache

# Code copié dans l'image, pour que l'image publiée par la CI se suffise à elle-même.
# En local, les fichiers compose montent le dépôt sur /workspace par-dessus cette copie.
# Placé après l'installation des dépendances : modifier le code ne réinstalle pas PyTorch.
COPY --chown=aidge:aidge . /workspace

USER aidge
WORKDIR /workspace

EXPOSE 7860
# Par défaut : l'interface (les fichiers compose précisent toujours leur commande)
CMD ["python", "-m", "aidge_in_space.app", "--host", "0.0.0.0", "--port", "7860"]
