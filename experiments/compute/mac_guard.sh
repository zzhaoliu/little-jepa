#!/usr/bin/env bash
# Run a command on the 8 GB Mac under the memory rule: start only if >= 30% memory is free; kill it if free falls below
# 15%; print its peak memory at the end. Output is shown live and copied to LOG.
# Usage: bash experiments/compute/mac_guard.sh LOG CMD ...
log=$1; shift
free() { memory_pressure | tail -1 | grep -o '[0-9]*%' | tr -d %; }
f=$(free); [ "$f" -ge 30 ] || { echo "GUARD: only $f% memory free (< 30%): not starting"; exit 1; }
echo "GUARD: $f% free, starting: $*"
"$@" > >(tee "$log") 2>&1 & pid=$!; peak=0
while kill -0 $pid 2>/dev/null; do
  r=$(ps -o rss= -p $pid | tr -d ' '); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r
  f=$(free); if [ "$f" -lt 15 ]; then kill $pid; echo "GUARD: KILLED at $f% free"; fi; sleep 3
done; wait $pid; c=$?
echo "GUARD: exit $c, peak memory $((peak / 1024)) MB"
