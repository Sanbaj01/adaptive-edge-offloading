#!/usr/bin/env bash
# Render every chapter and join them into one film.
#   ./render.sh          -> 1080p into out/hd/   (final)
#   ./render.sh -l       -> 480p  into out/low/  (quick preview)
# Needs the `manim` conda env (manimgl + ffmpeg + manimpango).
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate manim

Q="${1:---hd}"
case "$Q" in
  -l) OUT=out/low ;;
  -m) OUT=out/mid ;;
  *)  OUT=out/hd; Q=--hd ;;
esac
mkdir -p "$OUT"

SCENES=(
  part1_basics.py:C00_Intro
  part1_basics.py:C01_Problem
  part1_basics.py:C02_Score
  part1_basics.py:C03_Contestants
  part1_basics.py:C04_RL
  part1_basics.py:C05_FairTest
  part2_simulators.py:C06_Stage1
  part2_simulators.py:C07_Isaac
  part3_real_wifi.py:C08_ESP32
  part3_real_wifi.py:C09_Replay
  part3_real_wifi.py:C10_IsaacApartment
  part4_teams_and_summary.py:C11_Teams
  part4_teams_and_summary.py:C12_Perception
  part5_followups.py:C13_StressTests
  # part5_followups.py:C14_Mobile   (phase 3: added once the mobile-station results exist)
  part4_teams_and_summary.py:C13_Summary
)

: > "$OUT/list.txt"
for item in "${SCENES[@]}"; do
  file="${item%%:*}"; scene="${item##*:}"
  echo "== $scene"
  manimgl "$file" "$scene" -w "$Q" --video_dir "$OUT" > "$OUT/$scene.log" 2>&1 || { echo "FAILED: see $OUT/$scene.log"; exit 1; }
  echo "file '$scene.mp4'" >> "$OUT/list.txt"
done

ffmpeg -v error -y -f concat -safe 0 -i "$OUT/list.txt" -c copy "$OUT/MRS_project_explained.mp4"
echo "done: $OUT/MRS_project_explained.mp4"
