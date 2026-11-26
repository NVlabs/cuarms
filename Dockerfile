# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
# cuArms with its applications and tests. torch's wheels and cuRobo's CUDA backend bring the CUDA
# libraries; the NVIDIA container runtime brings the driver (and EGL, for headless rendering).
#
#   docker build -t cuarms .                          # CUDA 12; --build-arg CUDA=cu13 for CUDA 13
#   docker run --gpus all --rm cuarms python applications/pick_and_place.py
FROM ubuntu:22.04

ARG CUDA=cu12
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libegl1 libgl1 libglu1-mesa libglvnd0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.15 /uv /usr/local/bin/uv

ENV UV_PYTHON=3.11 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PYGLET_HEADLESS=true
WORKDIR /opt/cuarms

# Dependencies first, so source edits rebuild only the last layer; uv's download cache is a
# BuildKit cache mount, kept out of the image.
COPY pyproject.toml uv.lock README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY LICENSES LICENSES
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --extra ${CUDA} --extra render --extra test
COPY src src
COPY applications applications
COPY tests tests
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra ${CUDA} --extra render --extra test

ENV PATH=/opt/cuarms/.venv/bin:$PATH
CMD ["python", "-c", "import cuarms, torch; print('cuArms', cuarms.__all__, 'on', torch.cuda.get_device_name(0))"]
