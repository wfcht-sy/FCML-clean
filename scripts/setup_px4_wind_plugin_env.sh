#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REF_DIR="$PROJECT_ROOT/docs/px4_wind_reference"
PX4_DIR="${1:-${PX4_DIR:-$HOME/PX4-Autopilot}}"
LOG_DIR="$PX4_DIR/build/px4_sitl_default/rootfs/log"

log() {
    printf '[setup] %s\n' "$*"
}

fail() {
    printf '[error] %s\n' "$*" >&2
    exit 1
}

require_file() {
    local path="$1"
    [ -f "$path" ] || fail "Required file not found: $path"
}

require_dir() {
    local path="$1"
    [ -d "$path" ] || fail "Required directory not found: $path"
}

backup_and_copy() {
    local src="$1"
    local dst="$2"
    local backup="${dst}.fcml.bak"

    mkdir -p "$(dirname "$dst")"

    if [ -f "$dst" ] && ! cmp -s "$src" "$dst"; then
        cp -f "$dst" "$backup"
        log "Backed up existing file to $backup"
    fi

    install -m 0644 "$src" "$dst"
    log "Installed $(basename "$src") -> $dst"
}

write_logger_topics() {
    mkdir -p "$LOG_DIR"

    install -m 0644 \
        "$REF_DIR/logger_topics.txt" \
        "$LOG_DIR/logger_topics.txt"

    log "Installed logger topic configuration: $LOG_DIR/logger_topics.txt"
}

verify_content() {
    local cmake="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/CMakeLists.txt"
    local world="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds/windy.world"
    local cpp="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/src/gazebo_dynwind_plugin.cpp"
    local header="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/include/gazebo_dynwind_plugin.h"
    local logger_topics="$LOG_DIR/logger_topics.txt"
    local sitl_targets="$PX4_DIR/src/modules/simulation/simulator_mavlink/sitl_targets_gazebo-classic.cmake"

    grep -q 'add_library(gazebo_dynwind_plugin SHARED src/gazebo_dynwind_plugin.cpp)' "$cmake" \
        || fail "CMakeLists.txt does not register gazebo_dynwind_plugin"
    grep -q 'filename="libgazebo_dynwind_plugin.so"' "$world" \
        || fail "windy.world does not load libgazebo_dynwind_plugin.so"
    grep -q 'Subscribe("~/mean_wind_cmd"' "$cpp" \
        || fail "gazebo_dynwind_plugin.cpp is missing mean_wind_cmd subscription"
    grep -q 'Subscribe("~/gust_params_cmd"' "$cpp" \
        || fail "gazebo_dynwind_plugin.cpp is missing gust_params_cmd subscription"
    grep -q 'Wind.pb.h' "$header" \
        || fail "gazebo_dynwind_plugin.h is missing Wind.pb.h include"
    grep -q 'windy' "$sitl_targets" \
        || fail "sitl_targets_gazebo-classic.cmake does not expose the windy world target"
    grep -q '^vehicle_attitude 0$' "$logger_topics" \
        || fail "logger_topics.txt is missing the full-rate vehicle_attitude override"
}

log "Using PX4_DIR: $PX4_DIR"

require_dir "$PX4_DIR"
require_dir "$REF_DIR"

require_file "$REF_DIR/CMakeLists.txt"
require_file "$REF_DIR/windy.world"
require_file "$REF_DIR/gazebo_dynwind_plugin.cpp"
require_file "$REF_DIR/gazebo_dynwind_plugin.h"
require_file "$REF_DIR/logger_topics.txt"

require_file "$PX4_DIR/Tools/simulation/gazebo-classic/setup_gazebo.bash"
require_file "$PX4_DIR/Tools/simulation/gazebo-classic/sitl_run.sh"
require_file "$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/include/common.h"
require_file "$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/msgs/Wind.proto"
require_file "$PX4_DIR/src/modules/simulation/simulator_mavlink/sitl_targets_gazebo-classic.cmake"

backup_and_copy \
    "$REF_DIR/CMakeLists.txt" \
    "$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/CMakeLists.txt"
backup_and_copy \
    "$REF_DIR/windy.world" \
    "$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds/windy.world"
backup_and_copy \
    "$REF_DIR/gazebo_dynwind_plugin.cpp" \
    "$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/src/gazebo_dynwind_plugin.cpp"
backup_and_copy \
    "$REF_DIR/gazebo_dynwind_plugin.h" \
    "$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/include/gazebo_dynwind_plugin.h"

write_logger_topics
verify_content

log "PX4 wind-plugin reference files and logger topic override are in place."
log "Next step: cd \"$PX4_DIR\" && make px4_sitl_default gazebo_iris__windy"
