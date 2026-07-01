#!/usr/bin/env bash
# Stage 2: Conda / Python Environment setup
set -euo pipefail

# PX4 SITL simulation only supports Linux x86_64
if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    echo "[error] This environment setup script only supports Linux x86_64 (PX4 SITL requirement)." >&2
    echo "        Detected: $(uname -s) $(uname -m)" >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CONDA_HOME="${CONDA_HOME:-$HOME/miniconda3}"
ENV_NAME="${ENV_NAME:-fcml}"
MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"

log()  { printf "\033[1;32m[setup]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[warn ]\033[0m %s\n" "$*"; }
err()  { printf "\033[1;31m[error]\033[0m %s\n" "$*" >&2; }

activate_conda() {
    local target_home="$1"
    if [[ -f "$target_home/etc/profile.d/conda.sh" ]]; then
        source "$target_home/etc/profile.d/conda.sh"
        export PATH="$target_home/bin:$PATH"
    else
        err "Conda profile script not found at $target_home"
        exit 1
    fi
}

read -p "Install/Verify Miniconda and create Conda environment '$ENV_NAME'? [y/N] " response
if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then

    CONDA_EXE=""

    if command -v conda &>/dev/null; then
        CONDA_EXE=$(command -v conda)
        CONDA_HOME=$(dirname "$(dirname "$CONDA_EXE")")
        log "Detected system-wide conda at: $CONDA_EXE"
        log "Using existing Conda home: $CONDA_HOME"

    elif [[ -x "$CONDA_HOME/bin/conda" ]]; then
        log "Detected conda in specified CONDA_HOME: $CONDA_HOME/bin/conda"

    else
        log "No conda detected. Preparing to install Miniconda to $CONDA_HOME"
        installer="/tmp/miniconda.sh"
        
        log "Downloading Miniconda..."
        wget --connect-timeout=15 --tries=3 \
            "$MINICONDA_URL" \
            -O "$installer"
        
        if [[ ! -s "$installer" ]]; then
            err "Downloaded installer is empty. Please check your network connection."
            exit 1
        fi
        
        log "Running Miniconda installer (silent mode)..."
        bash "$installer" -b -p "$CONDA_HOME"
        rm -f "$installer"
    fi
 
    activate_conda "$CONDA_HOME"

    log "Creating conda environment: $ENV_NAME"
    if [[ ! -f "$PROJECT_DIR/environment.yml" ]]; then
        err "Did not find $PROJECT_DIR/environment.yml"
        exit 1
    fi

    if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
        log "Environment '$ENV_NAME' already exists. Updating dependencies..."
        conda env update -n "$ENV_NAME" -f "$PROJECT_DIR/environment.yml"
    else
        log "Creating new environment '$ENV_NAME'..."
        conda env create -n "$ENV_NAME" -f "$PROJECT_DIR/environment.yml"
    fi

    log "Python environment prepared successfully."
    warn "NOTE: you need to manually install PyTorch according to your hardware (see README)."
else
    log "Environment setup skipped."
fi
