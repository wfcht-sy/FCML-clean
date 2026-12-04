#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# apply_gazebo_dynwind_patch.sh
# 将 gazebo_dynwind_plugin 的 patch 应用到 PX4 gazebo-classic 中
# 可在 scripts/ 目录下执行，自动从 config.py 解析 PX4_DIR
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PATCH_FILE="$PROJECT_ROOT/docs/px4_wind_reference/gazebo_dynwind_plugin.patch"

# ---------- helpers ----------
log()    { printf '[apply-patch] %s\n' "$*"; }
success(){ printf '[apply-patch] ✓ %s\n' "$*"; }
warn()   { printf '[apply-patch] ⚠ %s\n' "$*" >&2; }
fail()   { printf '[apply-patch] ✗ %s\n' "$*" >&2; exit 1; }

# ---------- resolve PX4_DIR from config.py ----------
resolve_px4_dir() {
    local config_py="$PROJECT_ROOT/config.py"
    [ -f "$config_py" ] || fail "config.py not found at $config_py"

    # 优先使用环境变量，否则从 config.py 中解析
    if [ -n "${PX4_DIR:-}" ]; then
        echo "$PX4_DIR"
        return
    fi

    # 用 python 解析 config.py 中的 PX4_DIR 变量
    local px4_dir
    px4_dir=$(python3 -c "
import os, sys
sys.path.insert(0, '$PROJECT_ROOT')
from config import PX4_DIR
print(PX4_DIR)
" 2>/dev/null) || fail "Failed to parse PX4_DIR from config.py"

    echo "$px4_dir"
}

# ---------- locate gazebo-classic dir ----------
locate_gazebo_classic() {
    local px4_dir="$1"
    local gb_dir="$px4_dir/Tools/simulation/gazebo-classic/sitl_gazebo-classic"
    [ -d "$gb_dir" ] || fail "gazebo-classic directory not found: $gb_dir"
    [ -f "$gb_dir/CMakeLists.txt" ] || fail "CMakeLists.txt not found in $gb_dir"
    echo "$gb_dir"
}

# ---------- check if patch already applied ----------
is_patch_applied() {
    local gb_dir="$1"

    # 检查关键文件是否已存在
    if [ -f "$gb_dir/src/gazebo_dynwind_plugin.cpp" ] && \
       [ -f "$gb_dir/include/gazebo_dynwind_plugin.h" ] && \
       grep -q 'gazebo_dynwind_plugin' "$gb_dir/CMakeLists.txt" 2>/dev/null; then
        return 0
    fi
    return 1
}

# ---------- apply the patch ----------
apply_patch() {
    local px4_dir="$1"
    local gb_dir="$2"
    local patch_file="$3"

    [ -f "$patch_file" ] || fail "Patch file not found: $patch_file"

    # 创建备份目录
    local backup_dir="$PROJECT_ROOT/docs/px4_wind_reference/backup_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$backup_dir"

    # 备份将要被修改的文件
    log "Backing up original files to $backup_dir ..."
    cp "$gb_dir/CMakeLists.txt" "$backup_dir/CMakeLists.txt.orig" 2>/dev/null || true
    if [ -f "$gb_dir/worlds/windy.world" ]; then
        cp "$gb_dir/worlds/windy.world" "$backup_dir/windy.world.orig" 2>/dev/null || true
    fi

    # 尝试 dry-run
    log "Dry-run patch check..."
    if ! patch -p1 --dry-run -d "$px4_dir" < "$patch_file" 2>&1 | tail -5; then
        warn "Dry-run found issues (see above). Attempting patch with fuzz..."
    fi

    # 正式应用 patch
    log "Applying patch to $px4_dir ..."
    if patch -p1 -d "$px4_dir" < "$patch_file"; then
        success "Patch applied successfully."
    else
        fail "Patch application failed. Original files backed up at: $backup_dir"
    fi
}

# ---------- verify ----------
verify_patch() {
    local gb_dir="$1"

    local errors=0

    log "Verifying installed files..."

    # 检查新增的源码文件
    if [ -f "$gb_dir/src/gazebo_dynwind_plugin.cpp" ]; then
        success "src/gazebo_dynwind_plugin.cpp  present"
    else
        warn "src/gazebo_dynwind_plugin.cpp  MISSING"
        errors=$((errors + 1))
    fi

    if [ -f "$gb_dir/include/gazebo_dynwind_plugin.h" ]; then
        success "include/gazebo_dynwind_plugin.h  present"
    else
        warn "include/gazebo_dynwind_plugin.h  MISSING"
        errors=$((errors + 1))
    fi

    # 检查 CMakeLists.txt 是否注册了插件
    if grep -q 'add_library(gazebo_dynwind_plugin SHARED src/gazebo_dynwind_plugin.cpp)' "$gb_dir/CMakeLists.txt"; then
        success "CMakeLists.txt registers gazebo_dynwind_plugin (add_library)"
    else
        warn "CMakeLists.txt MISSING add_library for gazebo_dynwind_plugin"
        errors=$((errors + 1))
    fi

    if grep -q 'gazebo_dynwind_plugin' <(grep -A30 '^set(plugins' "$gb_dir/CMakeLists.txt" || true); then
        success "CMakeLists.txt lists gazebo_dynwind_plugin in plugins"
    else
        warn "CMakeLists.txt MISSING gazebo_dynwind_plugin from plugins list"
        errors=$((errors + 1))
    fi

    # 检查 windy.world 是否加载了新插件
    if grep -q 'libgazebo_dynwind_plugin.so' "$gb_dir/worlds/windy.world"; then
        success "windy.world loads libgazebo_dynwind_plugin.so"
    else
        warn "windy.world MISSING libgazebo_dynwind_plugin.so reference"
        errors=$((errors + 1))
    fi

    if [ "$errors" -eq 0 ]; then
        success "All checks passed."
    else
        fail "$errors verification check(s) failed. Review the patch output above."
    fi
}

# ====================== main ======================

log "=== gazebo_dynwind_plugin patch installer ==="

PX4_DIR=$(resolve_px4_dir)
log "PX4_DIR = $PX4_DIR"

GB_DIR=$(locate_gazebo_classic "$PX4_DIR")
log "gazebo-classic = $GB_DIR"

if is_patch_applied "$GB_DIR"; then
    TARGET_CPP="$GB_DIR/src/gazebo_dynwind_plugin.cpp"
    TARGET_HEADER="$GB_DIR/include/gazebo_dynwind_plugin.h"

    if grep -Fq 'const double gust_component = gust_amplitude * std::sin(t);' "$TARGET_CPP"; then
        verify_patch "$GB_DIR"
        success "The current gazebo_dynwind_plugin implementation is already installed."
        exit 0
    fi

    # The plugin is present but uses an older implementation. The CMake and
    # world entries are already installed, so update only the source/header.
    backup_dir="$PROJECT_ROOT/docs/px4_wind_reference/backup_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$backup_dir"
    cp -a "$TARGET_CPP" "$backup_dir/gazebo_dynwind_plugin.cpp.orig"
    cp -a "$TARGET_HEADER" "$backup_dir/gazebo_dynwind_plugin.h.orig"

    install -m 0644 "$PROJECT_ROOT/docs/px4_wind_reference/gazebo_dynwind_plugin.cpp" "$TARGET_CPP"
    install -m 0644 "$PROJECT_ROOT/docs/px4_wind_reference/gazebo_dynwind_plugin.h" "$TARGET_HEADER"
    verify_patch "$GB_DIR"
    success "Updated the existing gazebo_dynwind_plugin source and header."
    exit 0
fi

apply_patch "$PX4_DIR" "$GB_DIR" "$PATCH_FILE"
verify_patch "$GB_DIR"

success "gazebo_dynwind_plugin patch installed successfully!"
log "Next step: cd \"$PX4_DIR\" && make px4_sitl_default gazebo_iris__windy"
