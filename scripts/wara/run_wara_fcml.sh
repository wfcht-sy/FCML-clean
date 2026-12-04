#!/bin/bash
# ==============================================================================
# WARA experiment orchestration.
#
# Sequentially runs a matrix of (controllers × wind+wara conditions), then
# generates comparison plots.  Each condition is delegated to wara_mission.py
# which handles the full PX4 lifecycle.
#
# Usage:
#   # Single controller (backward-compatible default)
#   ./scripts/wara/run_wara_fcml.sh
#   ./scripts/wara/run_wara_fcml.sh FCML
#
#   # Multiple controllers  (comma-separated)
#   ./scripts/wara/run_wara_fcml.sh FCML,Baseline
#
#   # All six baselines used in the paper
#   ./scripts/wara/run_wara_fcml.sh all
#
#   # Environment variable also works (overrides positional arg)
#   WARA_CONTROLLERS=FCML,Baseline ./scripts/wara/run_wara_fcml.sh
# ==============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MISSION_SCRIPT="$SCRIPT_DIR/wara_mission.py"
PLOT_SCRIPT="$PROJECT_ROOT/scripts/evaluation/plot_cross_track_rmse_normal_vs_attack_pid_fcml.sh"

cd "$PROJECT_ROOT"

# ---- Resolve controller list ----
# Precedence: WARA_CONTROLLERS env > positional arg > default
if [[ -n "${WARA_CONTROLLERS:-}" ]]; then
    IFS=',' read -ra CONTROLLERS <<< "${WARA_CONTROLLERS:-}"
elif [[ -n "${1:-}" ]]; then
    if [[ "${1:-}" == "all" ]]; then
        # Same order as ALL_CONTROLLERS in wara_mission.py
        CONTROLLERS=( Baseline INDI L1 "Neural-Fly" FCML NoTriplet )
    else
        IFS=',' read -ra CONTROLLERS <<< "${1:-}"
    fi
else
    CONTROLLERS=( FCML )
fi

EXPERIMENTS=(
    "nowind_wara_on"
    "35wind_wara_on"
    "70wind_wara_on"
    "70p20sint_wara_on"
    "100wind_wara_on"
)

TOTAL=$(( ${#CONTROLLERS[@]} * ${#EXPERIMENTS[@]} ))
echo "============================================================"
echo "  WARA experiment sequence"
echo "  Controllers: ${CONTROLLERS[*]}"
echo "  Conditions:  ${#EXPERIMENTS[@]}"
echo "  Total runs:  ${TOTAL}"
echo "============================================================"

RUN=0
for ctrl in "${CONTROLLERS[@]}"; do
    export WARA_CTRL="$ctrl"

    for exp in "${EXPERIMENTS[@]}"; do
        RUN=$(( RUN + 1 ))
        echo ""
        echo "============================================================"
        echo "  [$RUN/$TOTAL] controller=$ctrl  condition=$exp"
        echo "============================================================"
        python3 "$MISSION_SCRIPT" --exp "$exp" --controller "$ctrl" \
            && echo "  [OK] $ctrl / $exp done." \
            || echo "  [FAIL] $ctrl / $exp returned non-zero, continuing..."
    done
done

echo ""
echo "============================================================"
echo "  All $TOTAL experiments done. Generating plots..."
echo "============================================================"

# wara_mission.py writes flat filenames; the plot reads wind subdirectories.
bash "$SCRIPT_DIR/organize_results.sh" || exit $?

echo "--- Plotting normal-vs-attack PID/FCML RMSE comparison ---"
bash "$PLOT_SCRIPT" || echo "  [WARN] Plot generation had issues (missing data?)."

echo ""
echo "Done. CSVs → results/evaluation/wara/"
echo "ULogs → results/evaluation/wara/"
echo "Index → results/evaluation/wara/flight_log_index.csv"
echo "Figures → figures/"

