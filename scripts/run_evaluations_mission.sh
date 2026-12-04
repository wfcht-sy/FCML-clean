#!/bin/bash

cd "$(dirname "$0")/.." || exit

# ==============================================================================
# Virtual Mission Mode: 5-Controller Comparative Evaluation Script
# PX4 startup, wind configuration and cleanup are managed by the Python runner.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 5 wind conditions (parameters defined in online_mission_compare.py)
test_winds=(nowind 35wind 70wind 70p20sint 100wind)

# 5 controllers under comparison
CONTROLLERS=("Baseline" "INDI" "L1" "Neural-Fly" "FCML" "NoTriplet")

# ==============================================================================
# Per-Controller Re-run Configuration
# Set to 'true' to force re-simulation even if data exists.
# Set to 'false' to fast-skip if data already exists.
# ==============================================================================
declare -A RERUN_CONFIG
RERUN_CONFIG=(
    ["Baseline"]=false
    ["INDI"]=false
    ["L1"]=false
    ["Neural-Fly"]=true
    ["FCML"]=false
    ["NoTriplet"]=false
)

# Optional global override via command line (e.g., bash run_evaluations_mission.sh true)
if [[ "$1" == "true" ]] || [[ "$1" == "--force-rerun" ]]; then
    echo ">>> [Info] Global force re-run override is enabled. All scenarios will be re-simulated."
    for ctrl in "${!RERUN_CONFIG[@]}"; do
        RERUN_CONFIG[$ctrl]=true
    done
fi

# NoTriplet uses the same runner, one wind at a time.
if [[ "$1" == "--no-triplet" ]]; then
    case "${2:-}" in
        nowind|35wind|70wind|70p20sint|100wind) ;;
        *) echo "Usage: $0 --no-triplet <wind>" >&2; exit 2 ;;
    esac
    CONTROLLERS=("NoTriplet")
fi

echo "======================================================"
echo "Starting Virtual Mission evaluation for ${#CONTROLLERS[@]} controller(s)"
echo "======================================================"

for ctrl in "${CONTROLLERS[@]}"; do
    for wind in "${test_winds[@]}"; do
        if [[ "$1" == "--no-triplet" && "$wind" != "$2" ]]; then
            continue
        fi
        CSV_FILES=("${PROJECT_ROOT}/results/evaluation/normal/${wind}/"*_"${ctrl}"_"${wind}".csv)
        
        # Check per-controller re-run flag
        if [ "${RERUN_CONFIG[$ctrl]}" = false ] && [ -f "${CSV_FILES[0]}" ]; then
            echo ">>> [Skip] Controller: ${ctrl} | Wind: ${wind} (Data already exists)"
            continue
        fi
        
        SUCCESS=0
        while [ $SUCCESS -eq 0 ]; do
            echo "------------------------------------------------------"
            echo ">>> [Test] Controller: ${ctrl} | Wind: ${wind}"

            # Include PX4 startup, flight and cleanup in the hard timeout.
            timeout 240 python3 scripts/missions/online_mission_compare.py --controllers "${ctrl}" --winds "${wind}"

            if [ $? -eq 0 ]; then
                echo ">>> [OK] Test case completed successfully!"
                SUCCESS=1
                sleep 2
            else
                echo ">>> [WARN] Deadlock or timeout detected, restarting this test case..."
            fi
        done
    done
done

# The NoTriplet wrapper retains its own plotting instructions.
if [[ "$1" == "--no-triplet" ]]; then
    exit 0
fi

echo "Evaluation completed. Generating comparison figures..."
python3 scripts/evaluation/plot_cross_track_rmse_by_controller.py
python3 scripts/evaluation/plot_trajectory_tracking_error_grid.py
python3 scripts/evaluation/plot_disturbance_estimation_grid.py

