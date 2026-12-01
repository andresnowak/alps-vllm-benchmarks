#!/usr/bin/env bash
# Install benchmark-client packages with uv into a fresh virtual environment, normally in
# container /tmp, which is RAM. uv's package and Python caches persist under CLIENT_CACHE, so the
# install takes seconds after the first job.
#
# Usage: CLIENT_CACHE=<persistent dir> client-env.sh <environment dir> <python version> <package>...
set -euo pipefail

usage="usage: client-env.sh <environment dir> <python version> <package>..."
ENV_DIR="${1:?${usage}}"
PYTHON_VERSION="${2:?${usage}}"
shift 2
(( $# )) || { echo "${usage}" >&2; exit 2; }
: "${CLIENT_CACHE:?CLIENT_CACHE must name a persistent cache directory}"

export UV_CACHE_DIR="${CLIENT_CACHE}/uv"
export UV_PYTHON_INSTALL_DIR="${CLIENT_CACHE}/uv-python"
UV="$(command -v uv || true)"
if [[ -z "${UV}" ]]; then
  # The vLLM image has no uv; install it beside the environment.
  python3 -m pip install --quiet --disable-pip-version-check --target "${ENV_DIR}.uv" uv
  UV="${ENV_DIR}.uv/bin/uv"
fi
"${UV}" venv --quiet --python "${PYTHON_VERSION}" "${ENV_DIR}"
"${UV}" pip install --quiet --python "${ENV_DIR}/bin/python" "$@"
