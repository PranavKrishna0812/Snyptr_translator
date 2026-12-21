#!/usr/bin/env bash
# Enable CUDA 12.x GPU acceleration on NVIDIA Jetson Orin (JetPack 6.x, Ubuntu 22.04).
# Installs/builds:
#   - onnxruntime-gpu (from Jetson AI Lab JP6 wheel index)
#   - CTranslate2 with CUDA/cuDNN (sm_87)
#   - sherpa-onnx with CUDA GPU execution provider
#
# Usage:
#   bash deploy/jetson_enable_cuda.sh [options]
#
# Options:
#   --venv <path>          Python venv path (default: .venv)
#   --max-perf             Set nvpmodel -m 0 and run jetson_clocks
#   --skip-ct2-build       Skip building CTranslate2 from source
#   --skip-sherpa-build    Skip building sherpa-onnx from source
#   --ort-version <ver>    ONNX Runtime GPU version for sherpa-onnx build (default: 1.18.1)
#   --build-dir <path>     Temporary source build directory (default: /tmp/snyptr_cuda_build)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VENV_DIR="${REPO_ROOT}/.venv"
MAX_PERF=0
SKIP_CT2=0
SKIP_SHERPA=0
ORT_VER="1.18.1"
BUILD_DIR="/tmp/snyptr_cuda_build"

while [ $# -gt 0 ]; do
    case "$1" in
        --venv)
            VENV_DIR="$2"
            shift 2
            ;;
        --max-perf)
            MAX_PERF=1
            shift
            ;;
        --skip-ct2-build)
            SKIP_CT2=1
            shift
            ;;
        --skip-sherpa-build)
            SKIP_SHERPA=1
            shift
            ;;
        --ort-version)
            ORT_VER="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '1,18p' "$0"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

echo "=== Snyptr-Translator: Jetson Orin CUDA Setup (JetPack 6.x) ==="

OS_NAME="$(uname -s)"
ARCH="$(uname -m)"
if [ "${OS_NAME}" != "Linux" ] || [ "${ARCH}" != "aarch64" ]; then
    echo "[ERROR] Expected Linux aarch64 (NVIDIA Jetson), detected ${OS_NAME} ${ARCH}." >&2
    exit 1
fi

if [ -f /etc/nv_tegra_release ]; then
    echo "[INFO] Tegra release: $(cat /etc/nv_tegra_release)"
else
    echo "[WARN] /etc/nv_tegra_release not found; continuing anyway."
fi

# 1. Ensure CUDA paths are exported in current shell and ~/.bashrc (idempotent)
export CUDA_HOME="/usr/local/cuda"
export PATH="/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

BASHRC_MARKER="# >>> snyptr-jetson-cuda >>>"
if [ -f "${HOME}/.bashrc" ] && ! grep -qF "${BASHRC_MARKER}" "${HOME}/.bashrc"; then
    cat >> "${HOME}/.bashrc" <<'EOF'

# >>> snyptr-jetson-cuda >>>
export CUDA_HOME=/usr/local/cuda
export PATH="/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# <<< snyptr-jetson-cuda <<<
EOF
    echo "[INFO] Added CUDA PATH/LD_LIBRARY_PATH exports to ~/.bashrc"
fi

if ! command -v nvcc >/dev/null 2>&1; then
    echo "[ERROR] nvcc not found. Ensure JetPack CUDA toolkit is installed at /usr/local/cuda." >&2
    exit 1
fi

NVCC_OUT="$(nvcc --version | tail -n 1)"
echo "[INFO] CUDA compiler: ${NVCC_OUT}"

CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
case "${CUDA_VER}" in
    12.6*) CU_TAG="cu126" ;;
    12.2*) CU_TAG="cu122" ;;
    12.8*) CU_TAG="cu128" ;;
    *)
        echo "[WARN] Unrecognized CUDA version '${CUDA_VER:-unknown}'; defaulting Jetson AI Lab index to jp6/cu126."
        CU_TAG="cu126"
        ;;
esac
JETSON_PIP_INDEX="https://pypi.jetson-ai-lab.io/jp6/${CU_TAG}"
echo "[INFO] Using Jetson AI Lab wheel index: ${JETSON_PIP_INDEX}"

# 2. Optional max-performance power mode and clocks
if [ "${MAX_PERF}" -eq 1 ]; then
    echo "[INFO] Enabling max Jetson power mode and locking clocks..."
    if command -v nvpmodel >/dev/null 2>&1; then
        sudo nvpmodel -m 0 || echo "[WARN] nvpmodel -m 0 failed; check supported power modes."
    fi
    if command -v jetson_clocks >/dev/null 2>&1; then
        sudo jetson_clocks || echo "[WARN] jetson_clocks failed."
    fi
fi

# 3. Install system build & audio dependencies
echo "[INFO] Installing apt build and audio dependencies..."
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    ninja-build \
    git \
    pkg-config \
    python3-dev \
    python3-venv \
    python3-pip \
    libportaudio2 \
    portaudio19-dev \
    libsndfile1

# 4. Create & activate Python virtual environment
if [ ! -d "${VENV_DIR}" ]; then
    echo "[INFO] Creating Python venv at ${VENV_DIR}..."
    python3 -m venv --system-site-packages "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
echo "[INFO] Active Python: $(command -v python3) ($(python3 --version))"

python3 -m pip install --upgrade pip wheel setuptools
echo "[INFO] Installing base Python dependencies (pinning numpy<2.0 for JetPack 6 ONNX Runtime GPU)..."
python3 -m pip install \
    "numpy<2.0" \
    sounddevice \
    pyserial \
    transformers \
    sentencepiece \
    huggingface_hub

# 5. Install ONNX Runtime GPU for JetPack 6
echo "[INFO] Installing onnxruntime-gpu from ${JETSON_PIP_INDEX}..."
python3 -m pip uninstall -y onnxruntime >/dev/null 2>&1 || true
python3 -m pip install --extra-index-url "${JETSON_PIP_INDEX}" onnxruntime-gpu
python3 -c "import onnxruntime as ort; p=ort.get_available_providers(); print('[INFO] ORT providers:', p); assert 'CUDAExecutionProvider' in p, 'CUDAExecutionProvider missing!'"

mkdir -p "${BUILD_DIR}"
NPROC="$(nproc)"

# 6. Build CTranslate2 with CUDA/cuDNN (sm_87) if not already CUDA-enabled
if [ "${SKIP_CT2}" -eq 1 ]; then
    echo "[INFO] Skipping CTranslate2 CUDA build (--skip-ct2-build)."
elif python3 -c "import ctranslate2; assert ctranslate2.get_cuda_device_count() > 0" >/dev/null 2>&1; then
    echo "[SKIP] CTranslate2 already has CUDA enabled."
else
    echo "[INFO] Building CTranslate2 with CUDA (sm_87) and cuDNN..."
    CT2_SRC="${BUILD_DIR}/CTranslate2"
    if [ ! -d "${CT2_SRC}" ]; then
        git clone --recursive --depth 1 https://github.com/OpenNMT/CTranslate2.git "${CT2_SRC}"
    fi
    rm -rf "${CT2_SRC}/build"
    mkdir -p "${CT2_SRC}/build"
    pushd "${CT2_SRC}/build" >/dev/null
    cmake .. \
        -DWITH_CUDA=ON \
        -DWITH_CUDNN=ON \
        -DWITH_MKL=OFF \
        -DOPENMP_RUNTIME=COMP \
        -DCMAKE_CUDA_ARCHITECTURES=87 \
        -DCMAKE_BUILD_TYPE=Release
    make -j"${NPROC}"
    sudo make install
    sudo ldconfig
    popd >/dev/null

    pushd "${CT2_SRC}/python" >/dev/null
    python3 -m pip install -r install_requirements.txt
    python3 setup.py bdist_wheel
    python3 -m pip install --force-reinstall dist/ctranslate2*.whl
    popd >/dev/null
fi

# 7. Build sherpa-onnx with CUDA GPU support for Jetson JetPack 6 if not already CUDA-enabled
if [ "${SKIP_SHERPA}" -eq 1 ]; then
    echo "[INFO] Skipping sherpa-onnx CUDA build (--skip-sherpa-build)."
elif (cd "${REPO_ROOT}" && python3 -c "import sys; sys.path.insert(0, 'src'); from cuda_utils import cuda_available_sherpa; raise SystemExit(0 if cuda_available_sherpa() else 1)") >/dev/null 2>&1; then
    echo "[SKIP] sherpa-onnx already supports provider='cuda' without CPU fallback."
else
    echo "[INFO] Building sherpa-onnx with CUDA GPU support (ORT=${ORT_VER})..."
    python3 -m pip install pybind11 cmake
    SHERPA_SRC="${BUILD_DIR}/sherpa-onnx"
    if [ ! -d "${SHERPA_SRC}" ]; then
        git clone --depth 1 https://github.com/k2-fsa/sherpa-onnx.git "${SHERPA_SRC}"
    fi
    python3 -m pip uninstall -y sherpa-onnx >/dev/null 2>&1 || true
    pushd "${SHERPA_SRC}" >/dev/null
    SHERPA_ONNX_CMAKE_ARGS="-DSHERPA_ONNX_ENABLE_GPU=ON -DSHERPA_ONNX_LINUX_ARM64_GPU_ONNXRUNTIME_VERSION=${ORT_VER}" \
        python3 -m pip install --no-build-isolation --verbose .
    popd >/dev/null
fi

# 8. Verify CUDA stack
echo ""
echo "[INFO] Running CUDA verification..."
cd "${REPO_ROOT}"
python3 scripts/verify_jetson_cuda.py

echo ""
echo "=== Done! Next steps ==="
echo "  1. Load CUDA env in new shells:  source deploy/jetson_cuda_env.sh"
echo "  2. Download models if missing:   python3 download_models.py --with-separator"
echo "  3. Strict CUDA check:            python3 scripts/verify_jetson_cuda.py --require-cuda"
