#!/usr/bin/env bash
###############################################################################
# setup_sam3.sh — Reproducible environment setup for SAM 3 Video Censorship
#
# Usage:
#   bash setup_sam3.sh
#
# The script:
#   1. Verifies system dependencies (python3, ffmpeg, git, nvcc).
#   2. Creates a Python virtual environment (sam3_env/).
#   3. Installs PyTorch 2.10.0 with CUDA 12.8 support.
#   4. Clones SAM 3 and pins it to a known-good commit (supply-chain safety).
#   5. Installs project Python dependencies from requirements.txt.
#   6. Creates the weights/ directory and prints checkpoint download instructions.
###############################################################################
set -euo pipefail

# ── Colours ──────────────────────────────────────────────────────────────── #
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[ OK ]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
err()   { echo -e "${RED}[ERR ]${NC}  $*" >&2; }

# ── Paths ─────────────────────────────────────────────────────────────────── #
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/sam3_env"
WEIGHTS_DIR="${PROJECT_DIR}/weights"
SAM3_DIR="${PROJECT_DIR}/sam3"

# ── Pinned versions ───────────────────────────────────────────────────────── #
# Pin SAM 3 to a specific commit to prevent silent supply-chain updates.
# Update this SHA when intentionally upgrading the SAM 3 dependency.
SAM3_REPO_URL="https://github.com/facebookresearch/sam3.git"
# TODO: replace <SAM3_COMMIT_SHA> with the verified commit hash once the
#       official SAM 3 repository is tagged for stable release.
SAM3_COMMIT="${SAM3_PINNED_COMMIT:-<SAM3_COMMIT_SHA>}"

TORCH_VERSION="2.10.0"
TORCHVISION_VERSION="0.21.0"
TORCH_CUDA_INDEX="https://download.pytorch.org/whl/cu128"

###############################################################################
# Step 1 — System dependency check
###############################################################################
info "=== Step 1: Verifying system dependencies ==="

for dep in python3 pip3 git ffmpeg; do
    if ! command -v "${dep}" &>/dev/null; then
        err "'${dep}' is not installed. Please install it before continuing."
        exit 1
    fi
    ok "'${dep}' found → $(command -v "${dep}")"
done

# nvcc — optional but required for GPU acceleration
if command -v nvcc &>/dev/null; then
    CUDA_VER_RAW="$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')"
    if [[ "${CUDA_VER_RAW}" =~ ^[0-9]+\.[0-9]+$ ]]; then
        CUDA_VER="${CUDA_VER_RAW}"
    else
        CUDA_VER="unknown"
        warn "Could not parse CUDA version from nvcc output."
    fi
    ok "nvcc (CUDA ${CUDA_VER}) found"
else
    warn "nvcc not found. CUDA acceleration will not be available."
    warn "Install the CUDA Toolkit: https://developer.nvidia.com/cuda-downloads"
fi

PYTHON_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
info "Python version: ${PYTHON_VER}"

###############################################################################
# Step 2 — Virtual environment
###############################################################################
info "=== Step 2: Creating virtual environment 'sam3_env' ==="

if [[ -d "${VENV_DIR}" ]]; then
    warn "Virtual environment already exists — reusing it."
else
    python3 -m venv "${VENV_DIR}"
    ok "Virtual environment created at ${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
ok "Virtual environment activated"

###############################################################################
# Step 3 — Upgrade pip toolchain
###############################################################################
info "=== Step 3: Upgrading pip, setuptools, and wheel ==="
pip install --upgrade pip setuptools wheel -q
ok "pip toolchain updated"

###############################################################################
# Step 4 — PyTorch with CUDA support
###############################################################################
info "=== Step 4: Installing PyTorch ${TORCH_VERSION} with CUDA support ==="

INSTALLED_TORCH="$(python3 -c "import torch; print(torch.__version__)" 2>/dev/null || true)"
if [[ -n "${INSTALLED_TORCH}" && "${INSTALLED_TORCH}" == "${TORCH_VERSION}"* ]]; then
    ok "PyTorch ${INSTALLED_TORCH} already installed — skipping."
else
    if [[ -n "${INSTALLED_TORCH}" ]]; then
        warn "Replacing existing PyTorch ${INSTALLED_TORCH} with ${TORCH_VERSION}."
    fi
    pip install \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        --index-url "${TORCH_CUDA_INDEX}"
    ok "PyTorch ${TORCH_VERSION} + torchvision ${TORCHVISION_VERSION} installed"
fi

###############################################################################
# Step 5 — Clone SAM 3 and pin to a known commit
###############################################################################
info "=== Step 5: Setting up SAM 3 repository ==="

if [[ "${SAM3_COMMIT}" == "<SAM3_COMMIT_SHA>" ]]; then
    warn "SAM3_PINNED_COMMIT is not set. Cloning latest main — NOT recommended for production."
    warn "Set SAM3_PINNED_COMMIT=<sha> to pin to a specific commit."
fi

if [[ -d "${SAM3_DIR}/.git" ]]; then
    CURRENT_COMMIT="$(git -C "${SAM3_DIR}" rev-parse HEAD)"
    if [[ "${SAM3_COMMIT}" == "<SAM3_COMMIT_SHA>" ]]; then
        ok "SAM 3 repository already exists at ${CURRENT_COMMIT} (unpinned)."
    elif [[ "${CURRENT_COMMIT}" == "${SAM3_COMMIT}" ]]; then
        ok "SAM 3 already at pinned commit ${SAM3_COMMIT}."
    else
        info "SAM 3 is at ${CURRENT_COMMIT}; checking out pinned commit ${SAM3_COMMIT}…"
        git -C "${SAM3_DIR}" fetch --quiet origin
        git -C "${SAM3_DIR}" checkout --quiet "${SAM3_COMMIT}"
        ok "SAM 3 updated to pinned commit ${SAM3_COMMIT}"
    fi
else
    git clone --quiet "${SAM3_REPO_URL}" "${SAM3_DIR}"
    if [[ "${SAM3_COMMIT}" != "<SAM3_COMMIT_SHA>" ]]; then
        git -C "${SAM3_DIR}" checkout --quiet "${SAM3_COMMIT}"
        ok "SAM 3 cloned and pinned to commit ${SAM3_COMMIT}"
    else
        ok "SAM 3 cloned (unpinned — latest main)"
    fi
fi

info "Installing SAM 3 in editable mode…"
pip install -e "${SAM3_DIR}" -q
ok "SAM 3 installed (editable)"

###############################################################################
# Step 6 — Project dependencies
###############################################################################
info "=== Step 6: Installing project dependencies from requirements.txt ==="

if [[ ! -f "${PROJECT_DIR}/requirements.txt" ]]; then
    err "requirements.txt not found in ${PROJECT_DIR}"
    exit 1
fi
pip install -r "${PROJECT_DIR}/requirements.txt" -q
ok "Project dependencies installed"

###############################################################################
# Step 7 — Checkpoint directory
###############################################################################
info "=== Step 7: Preparing weights directory ==="

mkdir -p "${WEIGHTS_DIR}"
CHECKPOINT_FILE="${WEIGHTS_DIR}/sam3.pt"

if [[ -f "${CHECKPOINT_FILE}" ]]; then
    ok "Checkpoint already present: ${CHECKPOINT_FILE}"
else
    warn "Checkpoint not found. To download it manually:"
    warn "  1. Request access at: https://huggingface.co/facebook/sam3"
    warn "  2. Authenticate:      huggingface-cli login"
    warn "  3. Download:"
    warn "     python3 -c \"from sam3.model_builder import download_ckpt_from_hf; download_ckpt_from_hf(version='sam3')\""
    warn ""
    warn "The pipeline will attempt an automatic download on first run if you are"
    warn "authenticated with HuggingFace."
    ok "weights/ directory ready at ${WEIGHTS_DIR}"
fi

###############################################################################
# Summary
###############################################################################
echo ""
echo -e "${GREEN}================================================${NC}"
echo -e "${GREEN}  SETUP COMPLETE${NC}"
echo -e "${GREEN}================================================${NC}"
echo ""
info "Activate the virtual environment:"
echo -e "    ${CYAN}source ${VENV_DIR}/bin/activate${NC}"
echo ""
info "Run the Streamlit dashboard (local access only):"
echo -e "    ${CYAN}streamlit run app.py --server.address 127.0.0.1 --server.port 8501${NC}"
echo ""
info "Run the CLI pipeline:"
echo -e "    ${CYAN}python3 censorship_pipeline.py input.mp4 \"face, license plate\" output.mp4${NC}"
echo ""
info "Authenticate with HuggingFace (required for checkpoint download):"
echo -e "    ${CYAN}huggingface-cli login${NC}"
echo ""
warn "Production deployments: see the Security section of README.md before"
warn "exposing the dashboard to a network."
