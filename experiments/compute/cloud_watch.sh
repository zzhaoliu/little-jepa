#!/usr/bin/env bash
# Watch a cloud run from the Mac (docs/CLOUD-GPU.md, "Watching and stopping a run"). Every EVERY seconds it copies the
# NEW part of the run's log home (a few KB: text only), reads the GPU usage, and prints one status line; red flags are
# printed as lines starting with ALERT. The local copy (out/cloud/<run>/<run>.log) survives a Pod crash.
# Usage (on the Mac, in the little-jepa folder):  bash experiments/compute/cloud_watch.sh IP PORT [EVERY=120]
# Settings: PRICE=0.89 ($/h, for the cost line)  BUDGET= ($, alert above it)  TOTAL= (steps, for the finish estimate)
#           STALL_MIN=20  KEY=~/.ssh/id_rsa  ROOT=/workspace/little-jepa
# Ends by itself when the run ends: exit 0 = finished cleanly, 2 = stopped by a guard / crashed, 3 = Pod unreachable.
# Ctrl-C stops watching only; the run goes on.
set -u
IP=$1; PORT=$2; EVERY=${3:-120}
PRICE=${PRICE:-0.89}; BUDGET=${BUDGET:-}; TOTAL=${TOTAL:-}; STALL_MIN=${STALL_MIN:-20}
KEY=${KEY:-$HOME/.ssh/id_rsa}; ROOT=${ROOT:-/workspace/little-jepa}
cd "$(dirname "$0")/../.."
remote() {                                         # IP "local" = this machine (for tests without a Pod)
  if [ "$IP" = local ]; then bash -c "$1"
  else ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -i "$KEY" -p "$PORT" "root@$IP" "$1"; fi
}
run=$(remote "cat $ROOT/out/logs/CURRENT") || { echo "ALERT cannot reach the Pod (or no run started)"; exit 3; }
dir="out/cloud/$run"; mkdir -p "$dir"; loc="$dir/$run.log"; touch "$loc"
L="$ROOT/out/logs/$run"
echo "watching $run every ${EVERY}s; local copy $loc"
fails=0; alerted=" "
alert() { case "$alerted" in *" $1 "*) ;; *) echo "ALERT $(date +%H:%M) $2"; alerted="$alerted$1 ";; esac; }
while true; do
  off=$(wc -c < "$loc" | tr -d ' ')
  # one call for the facts: log size, seconds since the log last changed, run alive (1/0), run seconds, GPU busy % and MiB
  meta=$(remote "now=\$(date +%s); a=0; p=\$(cat $L.pid 2>/dev/null); [ -n \"\$p\" ] && kill -0 \$p 2>/dev/null && a=1;
    echo \$(wc -c < $L.log) \$((now - \$(date -r $L.log +%s))) \$a \$((now - \$(date -r $L.pid +%s)));
    g=\$(ls -t $ROOT/out/logs/gpu_*.csv 2>/dev/null | head -1);
    [ -n \"\$g\" ] && tail -n 15 \$g | awk -F', ' '\$2 ~ /%/ {u=\$2; sub(/ %/,\"\",u); m=\$3; sub(/ MiB/,\"\",m); s+=u; n++} END {if (n) printf \"%d %d\", s/n, m}'" 2>/dev/null)
  if [ -z "$meta" ]; then
    fails=$((fails + 1)); [ $fails -ge 3 ] && alert unreach "Pod not answering for $((fails * EVERY / 60)) min (Wi-Fi, or the Pod stopped)"
    [ $fails -ge 15 ] && { echo "ALERT giving up: unreachable for $((fails * EVERY / 60)) min; local copy $loc"; exit 3; }
    sleep "$EVERY"; continue
  fi
  fails=0; set -- $meta; size=$1; age=$2; alive=$3; rs=$4; gpu=${5:-?}; mem=${6:-?}
  [ "$size" -gt "$off" ] && remote "tail -c +$((off + 1)) $L.log" >> "$loc"
  new=$(tail -c +$((off + 1)) "$loc")
  echo "$new" | grep -E '^(RES|GUARD|RUN|POD|Traceback)|Error' | sed 's/^/  | /'
  echo "$new" | grep -qiE '^RES .*\b(nan|inf)\b' && alert nan "nan/inf in the numbers: the model diverged (the guard stops it within 30 s)"
  echo "$new" | grep -q '^GUARD' && alert guard "the Pod's guard stopped the run: $(grep '^GUARD' "$loc" | tail -1)"
  echo "$new" | grep -qE '^Traceback|Error' && alert error "an error was printed: see $loc"
  step=$(grep -oE '^RES step [0-9]+' "$loc" | tail -1 | grep -oE '[0-9]+$'); step=${step:-0}
  cost=$(awk "BEGIN{printf \"%.2f\", $rs / 3600 * $PRICE}")
  eta=""; [ -n "$TOTAL" ] && [ "$step" -gt 0 ] && eta=" | finish in ~$(( rs * (TOTAL - step) / step / 60 )) min"
  echo "$(date +%H:%M) step $step${TOTAL:+/$TOTAL} | GPU ${gpu}% ${mem} MiB | run $((rs / 60)) min \$$cost$eta | last log line ${age}s ago"
  if [ "$alive" = 0 ]; then                        # final copy: the Pod writes RUN EXIT (and POD STOP) after the process ends
    sleep 15; off=$(wc -c < "$loc" | tr -d ' '); remote "tail -c +$((off + 1)) $L.log" >> "$loc"
    tail -c +$((off + 1)) "$loc" | sed 's/^/  | /'
    if grep -q '^RUN EXIT code 0' "$loc"; then echo "DONE: the run finished cleanly. Local copy: $loc"; exit 0; fi
    if grep -q '^USER STOP' "$loc"; then echo "STOPPED BY YOU: $(grep '^USER STOP' "$loc" | tail -1). Local copy: $loc"; exit 0; fi
    echo "ALERT the run is not running and did not finish cleanly: $(grep -E '^(RUN EXIT|GUARD|POD)' "$loc" | tail -2 | tr '\n' ' ')"; exit 2
  fi
  [ "$age" -gt $((STALL_MIN * 60)) ] && alert stall "no new log line for $((age / 60)) min"
  [ "$gpu" != "?" ] && [ "$gpu" -lt 5 ] && [ "$rs" -gt 300 ] && alert gpu "GPU busy only ${gpu}% for the last 30 s: waiting, hung, or probing on the CPU"
  [ -n "$BUDGET" ] && awk "BEGIN{exit !($cost > $BUDGET)}" && alert budget "cost \$$cost is over the budget \$$BUDGET"
  sleep "$EVERY"
done
