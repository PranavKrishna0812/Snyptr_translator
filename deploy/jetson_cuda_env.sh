#!/usr/bin/env bash
# Source this file on Jetson Orin (JetPack 6.x) before running Snyptr-Translator:
#   source deploy/jetson_cuda_env.sh

if [ -d "/usr/local/cuda" ]; then
    export CUDA_HOME="/usr/local/cuda"
    case ":${PATH}:" in
        *":/usr/local/cuda/bin:"*) ;;
        *) export PATH="/usr/local/cuda/bin:${PATH}" ;;
    esac
    case ":${LD_LIBRARY_PATH:-}:" in
        *":/usr/local/cuda/lib64:"*) ;;
        *) export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
    esac
fi

export ORT_CUDA_DEVICE_ID=0
export TRANSFORMERS_VERBOSITY=error
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -f "${REPO_ROOT}/.venv/bin/activate" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.venv/bin/activate"
fi
