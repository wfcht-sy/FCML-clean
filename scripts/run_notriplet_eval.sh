#!/bin/bash
# One-click evaluation script for NoTriplet online flight
# Uses run_evaluations_mission.sh to run each flight with Python-managed PX4 SITL.

set -e  # Stop on error

# Ensure execution from project root
cd "$(dirname "$0")/.."
echo "=========================================================="
echo "  Starting NoTriplet (MSE only) online ablation evaluation"
echo "=========================================================="

# 1. Copy the offline trained model without Triplet to models/fcml directory
echo "[1/2] Copying model weights..."
if [[ -f results/training/backbone_ablation/run_ours_no_triplet/best_model.pth ]]; then
    cp results/training/backbone_ablation/run_ours_no_triplet/best_model.pth models/fcml/notriplet.pth
    echo "Model copied to models/fcml/notriplet.pth"
elif [[ -f models/fcml/notriplet.pth ]]; then
    echo "Using existing model: models/fcml/notriplet.pth"
else
    echo "[ERROR] No NoTriplet model weights found." >&2
    exit 1
fi

# 2. Run online flight for five wind conditions sequentially
WINDS=("nowind" "35wind" "70wind" "100wind" "70p20sint")

echo "[2/2] Starting online flight tests by wind condition..."
for wind in "${WINDS[@]}"; do
    echo "----------------------------------------------------------"
    echo "  Testing wind condition: $wind"
    echo "----------------------------------------------------------"
    bash scripts/run_evaluations_mission.sh --no-triplet "$wind"
    
    # Pause after each flight to allow simulator and MAVSDK to disconnect and reset ports (UDP 14540)
    echo "  [$wind] Test completed, waiting 10 seconds for simulator reset and port release..."
    sleep 10
done

echo "=========================================================="
echo "  NoTriplet evaluation for all 5 wind conditions completed!"
echo "  You can now run the plotting script to view the comparison results:"
echo "  python scripts/evaluation/plot_online_tracking_triplet_vs_no_triplet.py"
echo "=========================================================="

