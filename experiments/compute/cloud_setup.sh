#!/usr/bin/env bash
# Rebuild everything on a FRESH rented GPU machine, in a few minutes (docs/CLOUD-GPU.md, step 3).
# Run it ON THE CLOUD MACHINE, from the unpacked code folder (the one holding jepa/, experiments/, tests/):
#   bash experiments/compute/cloud_setup.sh            -> checks, installs, data, tests, 200-step smoke test
#   bash experiments/compute/cloud_setup.sh RUN_ARGS   -> the same, then starts that run in the background, e.g.
#   bash experiments/compute/cloud_setup.sh experiments/push_t/e53_sigreg.py pred
# Everything it writes stays in this folder (.venv/, out/). It never uploads anything anywhere.
# Assumes a PyTorch image (CUDA and torch already installed): it does NOT install torch, so the GPU build matches the drivers.
set -euo pipefail
cd "$(dirname "$0")/../.."                         # the code folder
say() { printf '\n== %s ==\n' "$*"; }

say "1/6 the machine"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || { echo "no NVIDIA GPU visible: stop here"; exit 1; }
python3 --version
python3 -c "import torch, sys; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| GPU ok:', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "torch cannot see the GPU: pick a PyTorch template/image and start again"; exit 1; }
# Can this Pod stop itself (needed for AUTOSTOP and cloud_stop.sh)? Checked, not used here.
pod_id=${RUNPOD_POD_ID:-$(tr '\0' '\n' < /proc/1/environ 2> /dev/null | sed -n 's/^RUNPOD_POD_ID=//p' || true)}
echo "self-stop: runpodctl $(command -v runpodctl > /dev/null && echo found || echo MISSING) | Pod id ${pod_id:-MISSING}"

say "2/6 Python packages (a venv that reuses the image's torch)"
if [ ! -x .venv/bin/python ]; then python3 -m venv --system-site-packages .venv; fi
.venv/bin/python -m pip install -q --upgrade pip
# pymunk is pinned exactly: it is the physics engine, so another version could make different data (the fingerprint
# printed in step 3 must match the Mac's). The rest only need to be recent.
.venv/bin/python -m pip install -q "pymunk==6.11.1" "numpy>=2" scipy scikit-learn shapely matplotlib pytest
.venv/bin/python -c "import pymunk, numpy, sklearn, shapely; print('pymunk', pymunk.version, '| numpy', numpy.__version__, '| sklearn', sklearn.__version__)"

say "3/6 Push-T data from its seeds (no upload: about a minute)"
mkdir -p out/cache/pusht out/logs out/e52            # out/e52: where the e5x scripts write their curves
PYTHONPATH=. .venv/bin/python experiments/compute/pusht_data.py

say "4/6 tests"
.venv/bin/python -m pytest -q

# GPU usage log for everything from here on: every 2 s, % of time the GPU was busy and its memory in use.
# Low "utilization.gpu" during training = the GPU waits (usually on Python cutting batches). Started once per machine.
# (2026-12-09: every 10 s caught one reading of the 7 s smoke test; 2 s = 1,800 short lines an hour.)
if ! pgrep -f "nvidia-smi --query-gpu=timestamp" > /dev/null; then
  nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 2 \
    > "out/logs/gpu_$(date +%Y%m%d_%H%M).csv" 2>&1 &
  echo "GPU usage log started: out/logs/gpu_*.csv"
fi

say "5/6 smoke test: 200 training steps, seconds per step vs the Mac's 0.275"
PYTHONPATH=. .venv/bin/python experiments/compute/cloud_smoke.py --steps 200 --setting pred

say "6/6 the run"
if [ "$#" -eq 0 ]; then
  echo "no run given: setup done. Copy results back and STOP/TERMINATE the machine if you are finished (docs/CLOUD-GPU.md step 4)."
  exit 0
fi
run="$(basename "$1" .py)_${2:-run}_$(date +%Y%m%d_%H%M)"
log="out/logs/$run.log"
echo "$run" > out/logs/CURRENT                     # the watcher (cloud_watch.sh, on the Mac) reads this
# nohup: the run keeps going if your connection drops. cloud_run.sh adds the guards (nan, stall, time ceiling,
# AUTOSTOP); its settings come from the environment: STALL_MIN, MAX_HOURS, AUTOSTOP (see that file).
nohup bash experiments/compute/cloud_run.sh "$log" "$@" > /dev/null 2>&1 &
echo "started: $run (log $log)"
echo "watch it from the Mac:  bash experiments/compute/cloud_watch.sh IP PORT"
