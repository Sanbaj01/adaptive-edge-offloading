#!/usr/bin/env bash
# Move rendered videos (explainer_video/out) to the external SCANNER drive and leave a symlink,
# so render.sh keeps writing straight to the drive.
set -euo pipefail
cd "$(dirname "$0")"
DEST=/run/media/abhijeet/SCANNER/MRS_Project_data/explainer_video_out

[ -d /run/media/abhijeet/SCANNER ] || { echo "SCANNER drive not mounted: plug it in and open it in Files first."; exit 1; }
if [ -L out ]; then echo "out is already a link -> $(readlink out)"; exit 0; fi

mkdir -p "$DEST"
cp -r out/. "$DEST/"
# Verify every file arrived with the same size before removing the local copy.
( cd out && find . -type f -printf '%P %s\n' | sort ) > /tmp/explainer_src.txt
( cd "$DEST" && find . -type f -printf '%P %s\n' | sort ) > /tmp/explainer_dst.txt
if ! diff -q /tmp/explainer_src.txt /tmp/explainer_dst.txt >/dev/null; then
  echo "Copy mismatch; local files kept."; exit 1
fi
rm -r out
ln -s "$DEST" out
echo "Moved. explainer_video/out -> $DEST"
