#!/usr/bin/env bash
# Organize experiment results into per-wind-condition subdirectories.
# Usage: bash scripts/wara/organize_results.sh [wind_condition]
#   If omitted, all wind conditions found in the flat dir are organized.

set -euo pipefail

WARA_DIR="results/evaluation/wara"
INDEX="$WARA_DIR/flight_log_index.csv"
HEADER='timestamp,controller,wind,wara,duration_s,ulog_file,meta_file,eval_csv,status'
shopt -s nullglob

# Detect wind conditions from ULG, evaluation CSV and metadata filenames.
detect_winds() {
  local file stem
  for file in "$WARA_DIR"/*.ulg "$WARA_DIR"/*.csv; do
    stem=${file##*/}
    stem=${stem%.*}
    stem=${stem%_meta}
    if [[ "$stem" =~ ^[0-9]{8}_[0-9]{6}_.+_([^_]+)$ ]]; then
      printf '%s\n' "${BASH_REMATCH[1]}"
    fi
  done | sort -u
}

# Add the wind directory only if the file is there and the path is still flat.
update_path() {
  local wind="$1" name="$2"
  if [[ -n "$name" && "$name" != */* && -f "$WARA_DIR/$wind/$name" ]]; then
    printf '%s/%s' "$wind" "$name"
  else
    printf '%s' "$name"
  fi
}

if [[ -z "${1:-}" ]]; then
  echo "Organizing ALL wind conditions..."
  WINDS=$(detect_winds)
else
  echo "Organizing wind condition: $1"
  WINDS="$1"
fi

# Keep the nine-column format written by wara_mission.py.
if [[ -f "$INDEX" ]]; then
  if ! awk -F, -v header="$HEADER" '
    NR == 1 { sub(/\r$/, ""); if ($0 != header) exit 1 }
    NF != 9 { exit 1 }
    END { if (NR == 0) exit 1 }
  ' "$INDEX"; then
    echo "  [ERROR] Invalid nine-column index: $INDEX" >&2
    exit 1
  fi
fi

for wind in $WINDS; do
  SUBDIR="$WARA_DIR/$wind"
  files=("$WARA_DIR"/*_"$wind".csv "$WARA_DIR"/*_"$wind".ulg "$WARA_DIR"/*_"$wind"_meta.csv)
  count=${#files[@]}
  if [[ "$count" -eq 0 ]]; then
    echo "  [SKIP] $wind: no files found"
    continue
  fi

  mkdir -p "$SUBDIR"
  # Append new results without overwriting existing files.
  for file in "${files[@]}"; do
    if [[ -e "$SUBDIR/${file##*/}" || -L "$SUBDIR/${file##*/}" ]]; then
      echo "  [ERROR] File already exists: $SUBDIR/${file##*/}" >&2
      exit 1
    fi
  done

  echo "  Moving $count files for $wind → $SUBDIR/"
  mv -- "${files[@]}" "$SUBDIR/"
done

# Update the three file paths in the existing index.
if [[ -f "$INDEX" ]]; then
  echo ""
  echo "Updating flight_log_index.csv with new paths..."
  TMP=$(mktemp "$WARA_DIR/.flight_log_index.XXXXXX")
  trap 'rm -f -- "$TMP"' EXIT

  printf '%s\n' "$HEADER" > "$TMP"
  while IFS=',' read -r ts ctrl wind wara dur ulog meta eval status || [[ -n "$ts" ]]; do
    ulog=$(update_path "$wind" "$ulog")
    meta=$(update_path "$wind" "$meta")
    eval=$(update_path "$wind" "$eval")
    status=${status%$'\r'}
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
      "$ts" "$ctrl" "$wind" "$wara" "$dur" "$ulog" "$meta" "$eval" "$status" >> "$TMP"
  done < <(tail -n +2 "$INDEX")

  mv -- "$TMP" "$INDEX"
  trap - EXIT
  echo "  Done. Paths updated; original index columns retained."
fi

echo ""
echo "Summary:"
for wind in $WINDS; do
  subdir="$WARA_DIR/$wind"
  if [[ -d "$subdir" ]]; then
    n_files=$(ls "$subdir" | wc -l)
    echo "  $wind: $n_files files in $subdir/"
  fi
done
