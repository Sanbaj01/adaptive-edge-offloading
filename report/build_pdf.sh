#!/usr/bin/env bash
# Rebuild the formal report: numbers.json -> web/index.html -> MRS_project_report_formal.pdf.
# Run make_figures.py first if the result files changed. Needs Google Chrome or Chromium.
set -euo pipefail
cd "$(dirname "$0")"
python3 - <<'PY'
import json
n = json.load(open("numbers.json"))
keep = {k: n[k] for k in ("summary", "spots", "stations_d100", "latency_model")}
src = open("web/report.src.html").read()
assert src.count("/*NUMBERS*/null") == 1
open("web/index.html", "w").write(src.replace("/*NUMBERS*/null", json.dumps(keep, separators=(",", ":"))))
PY
CHROME=${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}
[ -n "$CHROME" ] || { echo "Chrome/Chromium not found; set CHROME=/path/to/browser"; exit 1; }
"$CHROME" --headless=new --no-pdf-header-footer --virtual-time-budget=6000 \
  --print-to-pdf="$PWD/MRS_project_report_formal.pdf" "file://$PWD/web/index.html"
