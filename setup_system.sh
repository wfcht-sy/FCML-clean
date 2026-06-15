#!/usr/bin/env bash
# Stage 1: Base system packages
set -euo pipefail

log()  { printf "\033[1;32m[setup]\033[0m %s\n" "$*"; }

read -p "Install or verify base system packages required by FCML? [y/N] " response
if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
    log "Updating apt package index..."
    sudo apt update
    log "Installing common runtime dependencies..."
    sudo apt install -y python3 python3-pip python3-venv git wget curl
    log "System setup complete."
else
    log "System setup skipped."
fi
