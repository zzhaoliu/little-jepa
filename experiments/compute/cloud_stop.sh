#!/usr/bin/env bash
# Stop a cloud run early, from the Mac (docs/CLOUD-GPU.md, "Watching and stopping a run"): marks the log, stops the
# training process, copies the rest of the log home, then stops the Pod (GPU billing ends). Terminate on the website after.
# Usage:  bash experiments/compute/cloud_stop.sh IP PORT ["reason"] [--keep-pod]
# --keep-pod: stop the run only (e.g. to start another run on the same Pod).
IP=$1; PORT=$2; why=${3:-"stopped by the learner"}; keep=${4:-}
KEY=${KEY:-$HOME/.ssh/id_rsa}; ROOT=${ROOT:-/workspace/little-jepa}
cd "$(dirname "$0")/../.."
remote() {
  if [ "$IP" = local ]; then bash -c "$1"
  else ssh -o BatchMode=yes -o ConnectTimeout=20 -i "$KEY" -p "$PORT" "root@$IP" "$1"; fi
}
run=$(remote "cat $ROOT/out/logs/CURRENT") || { echo "cannot reach the Pod: stop it on the website"; exit 1; }
L="$ROOT/out/logs/$run"
remote "echo 'USER STOP $(date -u +%FT%TZ): $why' >> $L.log; kill \$(cat $L.pid) 2>/dev/null; sleep 15; kill -9 \$(cat $L.pid) 2>/dev/null; true"
mkdir -p "out/cloud/$run"; loc="out/cloud/$run/$run.log"; touch "$loc"
off=$(wc -c < "$loc" | tr -d ' '); remote "tail -c +$((off + 1)) $L.log" >> "$loc"
echo "run stopped; last lines (local copy $loc):"; tail -4 "$loc" | sed 's/^/  | /'
if [ "$keep" = --keep-pod ]; then echo "Pod kept running (still billing)."; exit 0; fi
remote "bash $ROOT/experiments/compute/cloud_podstop.sh '$why' $L.log" && echo "Pod stopped: now Terminate it on the website." \
  || echo "Pod NOT stopped: stop and terminate it on the website."
