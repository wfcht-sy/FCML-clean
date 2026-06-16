#!/bin/bash
# =============================================================================
# PX4-Autopilot Reference Installation Script for FCML
#
# Usage:
#   bash install_px4.sh              # Install with default folder name
#   bash install_px4.sh <folder>     # Install to a custom folder
#
# Reference PX4 revision used in the FCML experiments:
#   git describe --always --tags -> v1.15.0-beta1-623-g2fd4150b38
#   git rev-parse HEAD           -> 2fd4150b389b0bac3812d577be0db70b3360587f
#
# Tested on Ubuntu 20.04 / 22.04 LTS, x86_64
# =============================================================================
set -euo pipefail

FOLDER_NAME="${1:-PX4-Autopilot}"
PX4_REPO_URL="https://github.com/PX4/PX4-Autopilot.git"
PX4_TARGET_COMMIT="2fd4150b389b0bac3812d577be0db70b3360587f"
PX4_TARGET_DESCRIBE="v1.15.0-beta1-623-g2fd4150b38"

SKIP_DOWNLOAD=false

# 1. Check if folder already exists
if [ -d "$FOLDER_NAME" ] && [ "$(ls -A "$FOLDER_NAME" 2>/dev/null)" ]; then
    echo "Directory '$FOLDER_NAME' already exists and is not empty."
    read -p "Do you want to REMOVE it and start fresh? (y/n/q to quit): " choice
    case "$choice" in
        [Yy]* )
            echo "Removing existing directory..."
            rm -rf "$FOLDER_NAME"
            mkdir "$FOLDER_NAME"
            ;;
        [Nn]* )
            echo "Skipping download step, using existing folder."
            SKIP_DOWNLOAD=true
            ;;
        * )
            echo "Exiting script."
            exit 1
            ;;
    esac
else
    mkdir -p "$FOLDER_NAME"
fi

# 2. Download PX4 source code
if [ "$SKIP_DOWNLOAD" = false ]; then
    echo "Cloning PX4-Autopilot reference revision for FCML..."
    git clone "$PX4_REPO_URL" "$FOLDER_NAME"
fi

# 3. Checkout the exact PX4 revision used by the experiments
cd "$FOLDER_NAME" || exit

if [ "$SKIP_DOWNLOAD" = false ]; then
    echo "Fetching tags and submodules..."
    git fetch --all --tags
    git checkout "$PX4_TARGET_COMMIT"
    git submodule sync --recursive
    git submodule update --init --recursive
else
    if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        echo "ERROR: '$FOLDER_NAME' is not a valid Git repository."
        exit 1
    fi

    CURRENT_COMMIT="$(git rev-parse HEAD)"
    CURRENT_DESCRIBE="$(git describe --always --tags 2>/dev/null || echo unknown)"

    echo "Using existing PX4 checkout:"
    echo "  current commit  : $CURRENT_COMMIT"
    echo "  current describe: $CURRENT_DESCRIBE"
    echo "  target commit   : $PX4_TARGET_COMMIT"
    echo "  target describe : $PX4_TARGET_DESCRIBE"

    if [ "$CURRENT_COMMIT" != "$PX4_TARGET_COMMIT" ]; then
        echo ""
        echo "WARNING: The existing checkout does not match the FCML reference PX4 revision."
        echo "If you need the exact reference environment, run:"
        echo "  git fetch --all --tags"
        echo "  git checkout $PX4_TARGET_COMMIT"
        echo "  git submodule update --init --recursive"
        echo ""
    fi
fi

# 4. Install toolchain dependencies
echo "Installing PX4 dependencies..."
bash Tools/setup/ubuntu.sh

# 5. Python compatibility fix
echo "Adjusting empy version for compatibility..."
pip uninstall -y empy 2>/dev/null || true
pip install empy==3.3.4

# 6. Final reminder
FINAL_COMMIT="$(git rev-parse HEAD)"
FINAL_DESCRIBE="$(git describe --always --tags 2>/dev/null || echo unknown)"

echo "----------------------------------------------------------------"
echo "PX4-Autopilot setup complete!"
echo ""
echo "Checked out PX4 revision:"
echo "  commit  : $FINAL_COMMIT"
echo "  describe: $FINAL_DESCRIBE"
echo ""
echo "IMPORTANT: Please REBOOT your computer before attempting to build."
echo "This ensures that user group changes and environment variables take effect."
echo ""
echo "After rebooting, verify the installation with:"
echo "  git describe --always --tags"
echo "  git log -1 --oneline"
echo "  cd $FOLDER_NAME && make px4_sitl gazebo-classic"
echo "----------------------------------------------------------------"
