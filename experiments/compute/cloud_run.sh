#!/usr/bin/env bash
# Run one training script on the Pod with guards (docs/CLOUD-GPU.md, "Watching and stopping a run").
# Usage (on the Pod, started by cloud_setup.sh step 6): bash cloud_run.sh LOG SCRIPT.py [ARGS...]
# Settings (environment variables, set before cloud_setup.sh):
#   STALL_MIN=20   no new log line for this many minutes -> the guard stops the run
#   MAX_HOURS=     time ceiling for the run (e.g. 1.5); empty = none
#   AUTOSTOP=0     1 = stop the Pod when the run ends, for any reason (overnight runs)
# The guard also stops the run on "nan" or "inf" in a RES line (a diverged model). Every event is a line in LOG:
#   RUN START / GUARD: <why> / RUN EXIT code <n> / POD STOP. The run's pid is in LOG with .pid instead of .log.
log=$1; shift
cd "$(dirname "$0")/../.."
here=$(pwd); py_bin=${PY_BIN:-.venv/bin/python}
mtime() { date -r "$1" +%s; }                     # works on Linux and macOS (local tests)
echo "RUN START $(date -u +%FT%TZ) cmd: $* | STALL_MIN=${STALL_MIN:-20} MAX_HOURS=${MAX_HOURS:-none} AUTOSTOP=${AUTOSTOP:-0}" >> "$log"
PYTHONPATH=. "$py_bin" -u "$@" >> "$log" 2>&1 &
py=$!; echo "$py" > "${log%.log}.pid"
t0=$(date +%s); max_s=""
[ -n "${MAX_HOURS:-}" ] && max_s=$(awk "BEGIN{print int(${MAX_HOURS} * 3600)}")
while kill -0 "$py" 2> /dev/null; do
  sleep "${GUARD_EVERY:-30}"
  kill -0 "$py" 2> /dev/null || break
  now=$(date +%s); age=$(( now - $(mtime "$log") )); why=""
  if grep -qiE '^RES .*\b(nan|inf)\b' "$log"; then why="nan/inf in a RES line (the model diverged)"
  elif [ "$age" -gt $(( ${STALL_MIN:-20} * 60 )) ]; then why="no new log line for $(( age / 60 )) min (stalled)"
  elif [ -n "$max_s" ] && [ $(( now - t0 )) -gt "$max_s" ]; then why="time ceiling MAX_HOURS=${MAX_HOURS} reached"
  fi
  if [ -n "$why" ]; then
    echo "GUARD: $why: stopping the run" >> "$log"
    kill "$py" 2> /dev/null; sleep 10; kill -9 "$py" 2> /dev/null
    break
  fi
done
wait "$py"; code=$?
echo "RUN EXIT code $code $(date -u +%FT%TZ) after $(( ($(date +%s) - t0) / 60 )) min" >> "$log"
if [ "${AUTOSTOP:-0}" = 1 ]; then
  # wait first: a stopped Pod without a volume loses its files, so the watcher (every 2 min) must copy the last lines
  # (2026-12-09 test: an immediate stop beat the watcher, the short run's log was lost)
  echo "POD STOP in ${AUTOSTOP_DELAY:-180} s (time for the watcher to copy these last lines)" >> "$log"
  sleep "${AUTOSTOP_DELAY:-180}"
  bash "$here/experiments/compute/cloud_podstop.sh" "run ended (code $code)" "$log"
fi
