# gitm-collector with the DCGM GPU source. Build from the collector/ directory:
#   docker build -t gitm-collector .
# The base is Ubuntu 24.04 and DCGM comes from NVIDIA's CUDA apt repo; the pinned version
# must match the nv-hostengine the container talks to (the H200 nodes run 4.7.1).
ARG UBUNTU=ubuntu:24.04
ARG DCGM_VERSION=1:4.7.1-2

FROM ${UBUNTU} AS nvidia-repo
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN A=$(uname -m); if [ "$A" = aarch64 ]; then R=sbsa; else R=x86_64; fi \
    && curl -fsSL -o /tmp/keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/$R/cuda-keyring_1.1-1_all.deb \
    && dpkg -i /tmp/keyring.deb && rm /tmp/keyring.deb

FROM nvidia-repo AS build
ARG DCGM_VERSION
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
        build-essential cmake git libcurl4-openssl-dev libpq-dev \
        datacenter-gpu-manager-4-core=${DCGM_VERSION} datacenter-gpu-manager-4-dev=${DCGM_VERSION} \
    && rm -rf /var/lib/apt/lists/*
COPY . /src/collector
RUN cmake -S /src/collector -B /build -DGITM_WITH_DCGM=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    && cmake --build /build --target gitm-collector -j"$(nproc)"

FROM nvidia-repo AS runtime
ARG DCGM_VERSION
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
        libcurl4t64 libpq5 datacenter-gpu-manager-4-core=${DCGM_VERSION} \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/gitm-collector /usr/local/bin/gitm-collector
# The binary's default alias and field tables are compiled in as paths under the source tree.
COPY data /src/collector/data
ENTRYPOINT ["gitm-collector"]
