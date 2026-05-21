#!/usr/bin/env bash
###############################################################################
# setup_sam3.sh — Entorno llave en mano para SAM 3 Video Censorship Pipeline
# Uso:  bash setup_sam3.sh
###############################################################################
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

info()  { echo -e "${CYAN}[INFO]${NC}  $1"; }
ok()    { echo -e "${GREEN}[ OK ]${NC}  $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $1"; }
error() { echo -e "${RED}[ERR ]${NC}  $1"; }

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/sam3_env"
WEIGHTS_DIR="${PROJECT_DIR}/weights"
SAM3_REPO_URL="https://github.com/facebookresearch/sam3.git"
SAM3_DIR="${PROJECT_DIR}/sam3"

###############################################################################
# 1. Verificación de dependencias del sistema
###############################################################################
info "=== Paso 1: Verificando dependencias del sistema ==="

declare -a SYS_DEPS=("python3" "pip3" "git" "ffmpeg")
for dep in "${SYS_DEPS[@]}"; do
    if ! command -v "$dep" &>/dev/null; then
        error "❌  '$dep' no está instalado. Instálalo antes de continuar."
        exit 1
    fi
    ok "'$dep' encontrado → $(command -v "$dep")"
done

# nvcc (CUDA Compiler) — opcional pero recomendado
if command -v nvcc &>/dev/null; then
    CUDA_VER=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')
    ok "nvcc (CUDA ${CUDA_VER}) encontrado"
else
    warn "nvcc no encontrado. Se requiere CUDA para aceleración GPU."
    warn "Instala CUDA Toolkit: https://developer.nvidia.com/cuda-downloads"
fi

PYTHON_VER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
info "Python versión: ${PYTHON_VER}"

###############################################################################
# 2. Crear y activar entorno virtual
###############################################################################
info "=== Paso 2: Creando entorno virtual 'sam3_env' ==="

if [ -d "${VENV_DIR}" ]; then
    warn "El entorno virtual ya existe. Se reutilizará."
else
    python3 -m venv "${VENV_DIR}"
    ok "Entorno virtual creado en ${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
ok "Entorno virtual activado"

###############################################################################
# 3. Actualizar pip, setuptools y wheel
###############################################################################
info "=== Paso 3: Actualizando pip, setuptools y wheel ==="
pip install --upgrade pip setuptools wheel -q
ok "pip, setuptools y wheel actualizados"

###############################################################################
# 4. Instalar PyTorch con soporte CUDA
###############################################################################
info "=== Paso 4: Instalando PyTorch con soporte CUDA ==="

if python3 -c "import torch; print(torch.__version__)" &>/dev/null; then
    TORCH_VER=$(python3 -c "import torch; print(torch.__version__)")
    warn "PyTorch ya instalado (versión ${TORCH_VER}). Saltando."
else
    info "Instalando PyTorch 2.10.0 con CUDA 12.8..."
    pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
    ok "PyTorch instalado correctamente"
fi

###############################################################################
# 5. Clonar SAM 3 e instalar en modo editable
###############################################################################
info "=== Paso 5: Clonando repositorio oficial de SAM 3 ==="

if [ -d "${SAM3_DIR}/.git" ]; then
    warn "El repositorio de SAM 3 ya existe. Actualizando..."
    cd "${SAM3_DIR}"
    git pull origin main
    cd "${PROJECT_DIR}"
else
    git clone "${SAM3_REPO_URL}" "${SAM3_DIR}"
    ok "Repositorio clonado en ${SAM3_DIR}"
fi

info "Instalando SAM 3 en modo editable..."
pip install -e "${SAM3_DIR}"
ok "SAM 3 instalado en modo editable"

###############################################################################
# 6. Instalar requirements.txt del proyecto
###############################################################################
info "=== Paso 6: Instalando dependencias adicionales (requirements.txt) ==="

if [ -f "${PROJECT_DIR}/requirements.txt" ]; then
    pip install -r "${PROJECT_DIR}/requirements.txt"
    ok "Dependencias adicionales instaladas"
else
    error "requirements.txt no encontrado en ${PROJECT_DIR}"
    exit 1
fi

###############################################################################
# 7. Descargar checkpoint oficial
###############################################################################
info "=== Paso 7: Descargando checkpoint oficial de SAM 3 ==="

mkdir -p "${WEIGHTS_DIR}"

# El checkpoint se descarga automáticamente desde HuggingFace al usar
# build_sam3_video_predictor() o build_sam3_predictor().
# Sin embargo, podemos descargarlo manualmente para tenerlo local.
# Requiere autenticación HF: hf auth login
CHECKPOINT_FILE="${WEIGHTS_DIR}/sam3.pt"

if [ -f "${CHECKPOINT_FILE}" ]; then
    ok "Checkpoint ya presente: ${CHECKPOINT_FILE}"
else
    warn "El checkpoint de SAM 3 requiere autenticación en HuggingFace."
    warn "Pasos para descargar:"
    warn "  1. Solicita acceso en https://huggingface.co/facebook/sam3"
    warn "  2. Ejecuta: pip install huggingface_hub && huggingface-cli login"
    warn "  3. Luego ejecuta:"
    warn "     python3 -c \"from sam3.model_builder import download_ckpt_from_hf; download_ckpt_from_hf(version='sam3')\""
    warn ""
    warn "El pipeline descargará automáticamente el checkpoint la primera vez"
    warn "si estás autenticado en HuggingFace."
    ok "Directorio weights/ creado en ${WEIGHTS_DIR}"
fi

###############################################################################
# Resumen final
###############################################################################
echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  SETUP COMPLETADO EXITOSAMENTE${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""
info "Para activar el entorno manualmente:"
echo -e "    ${CYAN}source ${VENV_DIR}/bin/activate${NC}"
echo ""
info "Para ejecutar el pipeline de censura:"
echo -e "    ${CYAN}python3 censorship_pipeline.py${NC}"
echo ""
info "Recuerda autenticarte en HuggingFace para descargar el checkpoint:"
echo -e "    ${CYAN}huggingface-cli login${NC}"
echo ""
