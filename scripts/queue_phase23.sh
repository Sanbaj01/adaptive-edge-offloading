#!/bin/bash
# Phase 2 (several fixed stations) then phase 3 (one mobile station, route vs PPO), both resumable.
#   nohup scripts/queue_phase23.sh > runs/isaac/queue_phase23.out 2>&1 &
P=${MRS_PROJECT:-$(cd "$(dirname "$0")/.." && pwd)}
$P/scripts/queue_stations.sh > $P/runs/isaac/queue_stations.out 2>&1
$P/scripts/queue_mobile_apt.sh > $P/runs/isaac/queue_mobile_apt.out 2>&1
echo "phase 2 + 3 done $(date +%T)"
