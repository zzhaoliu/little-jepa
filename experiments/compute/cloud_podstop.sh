#!/usr/bin/env bash
# Stop THIS Pod from inside it (docs/CLOUD-GPU.md, "Watching and stopping a run"). GPU billing ends; files outside a
# volume are wiped by RunPod; Terminate on the website afterwards. Usage (on the Pod): bash cloud_podstop.sh "reason" [LOG]
# The Pod's id and its own key live in the container's environment; an SSH session may not have them, so they are read
# from process 1's environment if missing (the container's first process always has them).
reason=${1:-"no reason given"}; log=${2:-/dev/null}
if [ -z "${RUNPOD_POD_ID:-}" ] && [ -r /proc/1/environ ]; then
  eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /; s/=/="/; s/$/"/')"
fi
echo "POD STOP $(date -u +%FT%TZ): $reason" >> "$log"
if [ -z "${RUNPOD_POD_ID:-}" ] || ! command -v runpodctl > /dev/null; then
  echo "POD STOP FAILED: runpodctl or the Pod id is missing: stop it on the website" | tee -a "$log"; exit 1
fi
runpodctl pod stop "$RUNPOD_POD_ID" >> "$log" 2>&1 || runpodctl stop pod "$RUNPOD_POD_ID" >> "$log" 2>&1 \
  || { echo "POD STOP FAILED: runpodctl refused: stop it on the website" | tee -a "$log"; exit 1; }
