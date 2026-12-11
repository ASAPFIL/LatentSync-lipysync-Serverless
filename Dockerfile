FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/LatentSync

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev build-essential \
    ffmpeg libgl1 ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python3 -m pip install uv==0.12.10 \
    && uv pip install --system --no-cache \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        --index-strategy unsafe-best-match \
        torch==2.5.1+cu124 torchvision==0.20.1+cu124 \
        tensorflow-cpu==2.16.1 -r requirements.txt \
    && python3 -m pip check

ARG LATENTSYNC_REVISION=a229c3948406bc2cf6eaf4873e662e70c6a04746
RUN mkdir LatentSync \
    && curl -fSL --retry 3 -o /tmp/latentsync.tar.gz \
        "https://codeload.github.com/bytedance/LatentSync/tar.gz/${LATENTSYNC_REVISION}" \
    && tar -xzf /tmp/latentsync.tar.gz -C LatentSync --strip-components=1 \
    && rm /tmp/latentsync.tar.gz

COPY pre_model.py .
RUN python3 pre_model.py \
    && mkdir -p checkpoints/auxiliary/models/buffalo_l \
    && curl -fSL --retry 3 -o /tmp/buffalo_l.zip \
        https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip \
    && unzip -j /tmp/buffalo_l.zip '*det_10g.onnx' '*2d106det.onnx' \
        -d checkpoints/auxiliary/models/buffalo_l \
    && rm /tmp/buffalo_l.zip

COPY app.py .
COPY utils/ utils/
CMD ["python3", "app.py"]
