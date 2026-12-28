#!/bin/sh
# The UI starts without a model and never downloads components during startup.
# Prepare persistent directories before CUDA/Python/Node can write caches.
set -eu
mkdir -p "${HOME:-/data/home}" "${XDG_DATA_HOME:-/data}" \
    "${XDG_STATE_HOME:-/data/state}" "${XDG_CONFIG_HOME:-/data/config}" \
    "${CUDA_CACHE_PATH:-/data/cuda-cache}" "${STRATA_HOME:-/data/host}" \
    "${STRATA_INSTALL_DIR:-/data/install}" "${STRATA_WORKSPACE:-/data/workspace}" \
    "${STRATA_DOCUMENTS_DIR:-/data/home/Documents}"
exec "$@"
