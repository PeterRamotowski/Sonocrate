FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SONOCRATE_LIBRARY_DIR=/music \
    SONOCRATE_DATA_DIR=/data

# System dependencies: ffmpeg/ffprobe for universal audio decoding, libsndfile for librosa
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    curl \
    && ffmpeg -hide_banner -muxers | grep -qw chromaprint \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python package dependencies first for better layer caching
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

# Pre-create mount points with permissive ownership so host UID:GID mapping works cleanly
RUN mkdir -p /music /data /data/models && chmod -R 777 /data

# Writable cache dirs for non-root UID:GID runs (librosa/numba JIT cache)
ENV NUMBA_CACHE_DIR=/tmp/numba_cache \
    XDG_CACHE_HOME=/tmp/.cache \
    HOME=/tmp

EXPOSE 8080

ENTRYPOINT ["sonocrate"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080"]
