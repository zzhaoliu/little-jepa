# Renting a cloud GPU (how to, for this repo)

Why: the next Push-T experiments need a ViT encoder (LeWM: ViT-tiny at 224 px, 6-layer predictor, ~140k steps at batch
128), about 100x the compute of our CNN. The 8 GB M1 does about 0.23 TFLOPS, so those runs would take weeks here.
This page is the method. Results of cloud runs go in `docs/experiments/<WORLD>.md` like any other run.
Prices below are snapshots from aggregator sites (late 2026); the provider's own pricing page is the truth on the day.

## 0. Do I need to rent a whole server so my files are kept?

No. Five ideas, one at a time:

1. **What you rent is a GPU by the hour (or second), inside a "container" or "VM".** A container is a sealed copy of
   Linux with Python and PyTorch already installed, running on someone else's big machine, with one GPU given to you.
   A VM (virtual machine) is the same idea with a whole pretend computer. Either way you get a terminal on a Linux machine.
2. **Its disk is temporary.** The disk that comes with it lives as long as the container. Two ways to end it:
   - **stop** (pause): the GPU is handed back and GPU billing stops. On RunPod, everything outside `/workspace` is wiped
     (including installed packages); `/workspace` is kept but still costs about $0.20 per GB per month while stopped.
     When you start again, the same machine may have no free GPU, so you may have to wait or move.
   - **terminate** (delete): everything on it is gone, and all billing stops.
3. **Storage that outlives the machine is a separate, small thing you can rent:** a "network volume" (RunPod: about
   $0.07 per GB per month; 20 GB = $1.40 a month) or Lambda's "persistent filesystem". You attach it to a machine
   when you start one. It is not a server; it is just a disk.
4. **We do not need it.** What would be lost on terminate is cheap to rebuild: the code is 1.6 MB (upload in seconds),
   the packages install in about a minute, and our Push-T data regenerates from its seed (`explore()` is deterministic;
   `explore_s0.npz` was rebuilt in 45 s on the M1, `held_s777` bit-identical on the same Mac; on another machine the numbers differ slightly: section 2). `cloud_setup.sh` does the rest.
   The only thing that must not be lost is the **results** (checkpoints, logs): copy them to the Mac before terminating.
5. **So the plan:** rent a GPU only for the hours a run takes; set up with the script (~5 min); copy results home;
   terminate. Add a network volume later only if a run needs a big dataset (for example LeWM's, section 2) or
   checkpoints you want to resume from on another day.

Rough costs: an RTX 4090 on RunPod is about $0.34 (Community Cloud) to $0.89 (Secure Cloud) per hour; an A100 about
$1.19 to $2.19. The smoke test (section 5) is about 15-30 minutes in all: well under $1.

## 1. Choosing a provider

| | RunPod | Lambda | Vast.ai |
|---|---|---|---|
| what it is | GPU containers ("Pods"), web page + terminal | full VMs, data-centre GPUs | a marketplace: many owners rent out their machines |
| RTX 4090 / hour | ~$0.34 Community, ~$0.89 Secure | not offered (A10 and up) | from ~$0.27, median ~$0.50 |
| A100 / hour | ~$1.19 to ~$2.19 | ~$1.29 to ~$1.99 (40 GB) | varies by owner |
| billing | per second; prepaid credit | per minute; card | per second; prepaid credit |
| stop (pause)? | yes; `/workspace` kept, billed | no: terminate only | yes; disk billed until deleted |
| kept storage | network volume ~$0.07/GB/month | persistent filesystem (check price) | per-machine disk only |
| for a beginner | easiest: PyTorch template, web terminal, clear buttons | simple, but often no free GPUs; no 4090 | cheapest, but owners vary in reliability; more choices to judge |

**Recommendation: RunPod, Secure Cloud, one RTX 4090, the "RunPod PyTorch" template.** Why:
1. Prepaid credit is a hard spending cap: put in a fixed amount (say $10-25), leave auto-top-up off, and you cannot spend
   more than that.
2. The PyTorch template has CUDA and torch ready, so `cloud_setup.sh` only adds our small packages.
3. A 4090 has 24 GB of GPU memory (our E53 model used about 1 GB on the M1 at batch 64) and is among the cheapest strong GPUs.
4. Secure Cloud (RunPod's own data centres) instead of Community (other people's machines): a bit dearer, more reliable,
   and our code sits on a machine the provider runs. Community is fine for a cheaper second try.

Move to an A100 only if a measurement says the 4090 is too small (GPU memory full) or too slow.

## 2. What goes up, and what never does

- **Up (each upload needs your OK, every time):** `jepa/`, `experiments/`, `tests/`, `pytest.ini`. That is all the
  code. There is no `requirements.txt`; the package list lives in `cloud_setup.sh` (step 2 of the script).
- **Never up:** `.git/`, `reading/`, `papers/`, `out/`, `.venv/`, `docs/` (not needed to run).
- **No data upload or download (slow home network): data is built where it is used.** Our data is rebuilt on the machine from its seed by `experiments/compute/pusht_data.py`. It prints
  a **fingerprint** (an md5 checksum of the frames, states and actions arrays: a short string that changes if any number
  changes). **The first session's fingerprints did not match the Mac's** (2026-12-09). Not a stale cache (the Mac rebuilds
  its own files bit-identical) and **not the numpy version** (the Mac with the cloud's numpy 2.5.4 still gives the Mac's
  fingerprint, every element equal): it is the machine itself (x86 cloud vs ARM Mac: compiled maths and physics round
  differently in the last digit, and Push-T's contacts amplify it). Size on the cloud side unknown. **Rule (the learner, 2026-12-09: the home network is too slow to move data
  files):** build all data on the machine that uses it, and treat cloud numbers like **another seed**: compare a cloud
  run with a control **rerun on the cloud**, not with a Mac number, whenever the effect sought is near seed-to-seed spread.
- **LeWM's dataset, if ever needed:** download it on the cloud machine from its original source (the LeWM / DINO-WM
  release), not from the Mac; our converters are `experiments/push_t/lewm_data_convert.py` and `dinowm_to_h5.py`.
  It is several GB, so that is when a network volume pays: download once, keep it on the volume.

How to pack and send the code, from the Mac (in the little-jepa folder). `COPYFILE_DISABLE=1`, `--no-xattrs` and
`--no-mac-metadata` keep macOS file labels out (Linux prints "Ignoring unknown extended header" for each one);
`--uname root --gname root --uid 0 --gid 0` keeps your Mac user name out of the archive:

```bash
COPYFILE_DISABLE=1 tar czf ~/little-jepa-code.tgz --no-xattrs --no-mac-metadata --uname root --gname root --uid 0 --gid 0 --exclude='__pycache__' --exclude='.DS_Store' jepa experiments tests pytest.ini
```

```bash
scp -P PORT ~/little-jepa-code.tgz root@IP:/workspace/
```

`IP` and `PORT` come from the SSH steps below.

### SSH, step by step

1. **What SSH is.** A way to type into another computer's terminal from yours, over the internet, encrypted. `ssh`
   opens the terminal; `scp` copies files over the same connection. (Same thing as Mac -> Jetson, done before.)
2. **How it knows it's you: a key pair.** Two files on the Mac, made once: `~/.ssh/id_rsa` (the **private** key: never
   leaves the Mac, never pasted anywhere) and `~/.ssh/id_rsa.pub` (the **public** key: safe to give out). The machine
   holding the public key lets in only the computer holding the matching private key. No password is sent.
   This Mac already has a pair (made 2026-01, used for the Jetson), so step 3 reuses it. (Only if it were missing:
   `ssh-keygen -t ed25519`, then use `id_ed25519.pub` below.)
3. **Give RunPod the public key, before creating the Pod** (a Pod only gets the keys that were in the account when it
   was created). Copy it to the clipboard:
   ```bash
   pbcopy < ~/.ssh/id_rsa.pub
   ```
   Then RunPod web page -> Settings -> SSH Public Keys -> paste -> save. It is one long line starting `ssh-rsa`.
4. **Create the Pod** (Secure Cloud, RTX 4090, "RunPod PyTorch" template; TCP port 22 is exposed by that template).
5. **Find the address.** Pod -> Connect -> "SSH over exposed TCP". It shows a line like
   `ssh root@203.0.113.7 -p 22045 -i ~/.ssh/id_ed25519`: here IP = `203.0.113.7`, PORT = `22045`, the user is `root`
   (the machine's administrator; normal on a rented container). Use this one, not the "basic SSH" line through
   `ssh.runpod.io`: that one cannot copy files (`scp` fails there).
6. **Connect** (with your IP and PORT; `-i` names your private key):
   ```bash
   ssh root@IP -p PORT -i ~/.ssh/id_rsa
   ```
   The first time it asks "The authenticity of host ... can't be established ... continue connecting?": type `yes`
   (it notes the machine in `~/.ssh/known_hosts`). If your key has a passphrase, it asks for it: that is your Mac's key
   password, typed by you. The prompt changes to something like `root@abc123:/#`: you are on the cloud machine.
   `exit` comes back to the Mac.
7. **Copy files** (from a Mac terminal, not inside the ssh session): `scp` takes the port as capital `-P`
   (`ssh` uses small `-p`), and `-i` the same key. Up: `scp -P PORT -i ~/.ssh/id_rsa FILE root@IP:/workspace/`;
   down: swap the two ends.
8. **Every new Pod has a new IP and PORT**, so steps 5-7 use fresh numbers each time; the key (step 3) stays.

If it fails: "Permission denied (publickey)" = the Pod was created before the key was added (make a new Pod) or the
wrong `-i` file; "Connection refused / timed out" = wrong PORT, or the Pod is still starting (wait a minute).

On the cloud machine:

```bash
mkdir -p /workspace/little-jepa && cd /workspace/little-jepa && tar xzf ../little-jepa-code.tgz
```

## 3. The setup script

`experiments/compute/cloud_setup.sh`, run on the cloud machine from the code folder:

```bash
bash experiments/compute/cloud_setup.sh
```

What it does, in order (it stops at the first failure):
1. checks there is an NVIDIA GPU and that torch can see it (`torch.cuda.is_available()`);
2. makes `.venv` reusing the image's torch (so the GPU build matches), installs pymunk 6.11.1 (pinned: it is the physics),
   numpy, scipy, scikit-learn, shapely, matplotlib, pytest;
3. rebuilds the Push-T data and prints the fingerprints;
4. runs `pytest -q`;
5. starts a GPU usage log (`out/logs/gpu_*.csv`, a line every 2 s: % of time the GPU was busy, memory used; low
   busy % during training = the GPU waits on Python), then runs the 200-step smoke test (section 5);
6. if you add a run after it, e.g. `bash experiments/compute/cloud_setup.sh experiments/push_t/e53_sigreg.py pred`,
   starts it in the background with `nohup` (keeps running if your connection drops), logging to `out/logs/<name>.log`.

**Device (done 2026-12-09, the learner: the shared helper).** On the Mac the GPU is `"mps"`, on an NVIDIA machine
`"cuda"`. `jepa/tools/device.py` holds the difference in one place: `pick()` (cuda, else mps, else cpu), `sync(dev)` (wait
for the GPU, for timing), `gpu_memory_gb(dev)`. Switched to it: `e52_data.py` (its `dev` was mps-or-CPU: on the cloud it
silently trained on the CPU), so the four scripts importing `dev` from it, `e53_sigreg.py` (its `torch.mps` calls would
crash at step 200; `swap()` now says "n/a" off the Mac), and `cloud_smoke.py`. Other scripts still write `"mps"` or call
`torch.mps.*` (e.g. `e53_predictor.py`, `e53_cheap_half.py`): switch each one when it is next rerun on the cloud.

## 4. Results home, then stop the bill

Copy results to the Mac (from the Mac; into `out/cloud/`, which git ignores):

```bash
mkdir -p out/cloud/run1/cache
```

```bash
scp -P PORT -r root@IP:/workspace/little-jepa/out/logs root@IP:/workspace/little-jepa/out/e52 root@IP:/workspace/little-jepa/out/cloud_smoke.txt out/cloud/run1/
```

```bash
scp -P PORT "root@IP:/workspace/little-jepa/out/cache/pusht/*.pt" out/cloud/run1/cache/
```

Logs, curves and checkpoints only: the `.npz` data is not copied back (it regenerates, and is 400 MB).

Then, on RunPod's page: **Terminate** the Pod (bin icon), not just Stop, unless you will come back within a day.
Check the Pods list is empty and the "spend per hour" shown is $0.00.

**Cost-safety checklist (every session):**
1. Prepaid credit only, auto-top-up off: the most you can lose is the balance.
2. Before starting, write down: the GPU, its price per hour, the planned hours, and the stop time.
3. Estimate first: hours = steps x seconds per step / 3600 (seconds per step from the smoke test). Example: 40,000 steps
   x 0.03 s = 1,200 s = 20 min; at $0.89/h that is $0.30.
4. Smoke test before any long run (section 5); never start a long run on a machine you have not measured.
5. Long runs: start them with the script (`nohup`, log file), so a dropped connection does not kill them.
6. Results copied and opened on the Mac **before** terminating.
7. Terminate, then check the Pods list is empty and no volume you did not mean to keep is listed (volumes bill monthly).
8. If you used a network volume: it bills until deleted. Write its name and size in STATUS.md so it is not forgotten.

## 5. First smoke test: how fast is the cloud GPU for us?

**What:** `experiments/compute/cloud_smoke.py` trains 200 steps of the `e53_sigreg.py pred` setting (our CNN at 64 px,
LeWM's predictor, LeWM's SIGReg, batch 128), after 20 untimed warm-up steps. It writes nothing else (no checkpoint).

| symbol | meaning |
|---|---|
| s_cloud | seconds per training step on the cloud GPU (200 steps timed, GPU synchronised before and after) |
| s_mac | the same on the M1: 0.275 s (PUSH-T.md E53 item 14); 0.125 s for `--setting hist` |
| speed-up | s_mac / s_cloud: how many times faster |

Example: if s_cloud = 0.025 s, speed-up = 0.275 / 0.025 = 11: a 40k-step run that took 3 h on the Mac takes 17 min.

How to read it: our model is small (62 GFLOP per step), so a big GPU may wait on Python cutting batches on the CPU;
then the speed-up is smaller than the GPU's raw power suggests. That is still useful: it tells us whether data
preparation, not the GPU, is the next bottleneck before the ViT runs (which are ~100x more work per step, so the GPU
will matter far more there).

A rule to set before running (proposal, yours to change): speed-up >= 5: the cloud GPU is used properly, go on to plan
the ViT runs with the measured price per step; speed-up < 5: stop and find out why (CPU-bound batches, GPU not used)
before paying for anything long. Time: about 5 minutes of setup plus under a minute of timing. Cost: under $0.50.

## 6. Watching and stopping a run

Four scripts in `experiments/compute/`; two run on the Pod, two on the Mac. Only small text crosses the network.

| script | where | what it does |
|---|---|---|
| `cloud_run.sh` | Pod (started by `cloud_setup.sh` step 6) | runs the training script with **guards**: stops it on `nan`/`inf` in a RES line, on no new log line for `STALL_MIN` (20) minutes, or at `MAX_HOURS`; with `AUTOSTOP=1`, stops the Pod when the run ends for any reason. Every event is a line in the log (`RUN START`, `GUARD: why`, `RUN EXIT code n`, `POD STOP`) |
| `cloud_podstop.sh` | Pod | stops this Pod from inside (`runpodctl pod stop`); used by the two above and below |
| `cloud_watch.sh` | Mac | every 2 min: copies the **new** log lines home (`out/cloud/<run>/`), prints one status line (step, GPU busy %, minutes, cost, finish estimate) and `ALERT` lines (nan, guard stop, error, stall, GPU idle, over budget, Pod unreachable); ends by itself when the run ends |
| `cloud_stop.sh` | Mac | stops the run early: marks the log `USER STOP`, stops the process, copies the rest of the log home, stops the Pod (`--keep-pod` to keep it) |

Start a run (on the Pod; the settings go before the command):

```bash
MAX_HOURS=1.5 AUTOSTOP=1 bash experiments/compute/cloud_setup.sh experiments/push_t/e53_sigreg.py pred
```

Watch it (on the Mac; `TOTAL` = the run's last step, for the finish estimate; `BUDGET` in $):

```bash
TOTAL=40000 BUDGET=2 bash experiments/compute/cloud_watch.sh IP PORT
```

Stop it early (on the Mac):

```bash
bash experiments/compute/cloud_stop.sh IP PORT "why I stopped it"
```

How to read an ALERT: `nan` = the model diverged (the guard has already stopped it); `stall` = no progress line for
20 min (a hang, or a long probe: look at the last line); `GPU idle` = below 5% busy for 30 s (hung, or a CPU-only
probe phase); `unreachable` = your Wi-Fi or the Pod stopped. Tested 2026-12-09 on the Mac with a fake run (clean finish, nan, stall, early stop),
then on a real Pod (RTX 2000 Ada): `runpodctl` and the Pod id found; the watcher over SSH (log copied home byte-identical,
GPU busy % read); the early stop of a real `e53_sigreg.py run`; the Pod stopped itself after an `AUTOSTOP=1` run. The
self-stop was faster than the watcher, so the short run's last lines were lost: `cloud_run.sh` now waits
`AUTOSTOP_DELAY` (180 s) before stopping the Pod; re-tested OK (PUSH-T E53 item 26: the results reach the Mac first, the Pod stops ~12 s after the wait). "GPU busy %" counts the time the GPU runs
anything, not how much of its arithmetic is used (85-92% busy here while ~2% of the arithmetic).

Overnight: `AUTOSTOP=1` and a `MAX_HOURS` ceiling, plus a volume disk at `/workspace` if the checkpoints must survive
the stop (without one, a stopped Pod's files are wiped; the watcher's copy of the log is on the Mac). The watcher needs
the Mac awake and online; the guards do not.

## What the first session taught (2026-12-09, RunPod, RTX 4090)

The numbers are logged in `docs/experiments/PUSH-T.md` (smoke-test entry); this is only what changes the how-to.
1. **The whole cycle works and is cheap:** Pod start to terminate ~30 min, under $0.50. Setup ~4-5 min (image ~1-2 min,
   packages ~1 min, data 75 s, tests 24 s), so there is nothing worth keeping between sessions.
2. **RunPod's screens differ from older guides:** no Secure/Community switch on the deploy page (late 2026);
   Terminate is not in the "..." menu: **Stop first, then Terminate** appears. The Connect panel prints
   `-i ~/.ssh/id_ed25519` whatever your key is: use your own key file (here `~/.ssh/id_rsa`).
3. **Without a volume, "Nothing mounted at /workspace" is fine:** `/workspace` still exists as a normal folder.
4. **The template's torch (2.8) differs from the Mac's (2.13); the tests passed on it.** Keep running the tests
   in the setup: they are the check that a version change broke nothing.
5. **Run long jobs with `nohup` and a log file, and copy results home before stopping:** the SSH connection dropped
   once, mid-copy, when the Pod was stopped; the log had already been copied.
6. **A small model barely uses a big GPU** (2% of the 4090's arithmetic; Python cutting batches dominates): the
   speed-up is set by overhead, not by the card. Expect more from the ViT runs (about 100x the arithmetic per step).

## How to work on the Pod: the same as working locally (2026-12-10, E53 items 28-33)

What went wrong across three Pod sessions, and the rule each one gives. The learner's frame: working on the cloud should
feel like working in a local terminal; the only extra is a copy of the output, kept to take home.

| what happened | rule |
|---|---|
| a chain script piped steps through `grep RES`: every other line (warnings, errors) was thrown away | never filter a task's output; filter only what you *read* |
| one live tab mixed all logs and the hardware line | **one task = one tmux session on the Pod = one terminal tab on the Mac** |
| hidden "wait, then download, then stop" jobs on the Mac failed silently (zsh does not split `$R` into words: every check was "command not found") | no hidden waiting jobs; watch the live tab, run short steps directly and read their output |
| the GPU sat idle 23 min while a CPU probe ran inside both training loops; noticed by the learner on the RunPod page | training scripts train and save; probes and planning are separate tasks after, each in its own session; a `hw` session shows GPU busy %, GPU memory, CPU cores used of the Pod's limit, RAM of its limit |
| 46 workers on a 5-core Pod: 44 memory kills (item 28) | read the Pod's real limits from its cgroup (`cpu.cfs_quota_us`, `memory.limit_in_bytes`), not `nproc`/`free` |
| a checkpoint lost when the Pod stopped before download (item 31) | download every checkpoint, load-test it on the Mac, *then* stop the Pod |
| the Pod idled after work was done | stop the Pod in the same step as the last check: nothing runs = no Pod |
| we already had tested tools (`cloud_run.sh` guards, `cloud_watch.sh`) and bypassed them with ad-hoc scripts | use and improve the tools; do not improvise a new chain each session |

**The procedure:**
1. **Up:** upload the code archive (`jepa experiments tests pytest.ini`, ~200 KB); `cloud_setup.sh` (packages, data, tests,
   smoke test). Read the limits: `cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/memory/memory.limit_in_bytes`.
2. **Start each task in its own tmux session**, full output on screen and copied to a log:
   `tmux new-session -d -s NAME "CMD 2>&1 | tee out/logs/NAME.log; echo FINISHED; sleep infinity"`.
   Plus `hw`: `tmux new-session -d -s hw "bash live_hw.sh | tee out/logs/hw.log"`.
3. **Watch each in its own tab:** `ssh -t -p PORT root@IP tmux attach -t NAME` (detach: Ctrl-b then d; scroll: Ctrl-b then
   `[`, q to leave). Anyone can attach the same session at once; a dropped connection stops nothing.
4. **GPU tasks first, CPU tasks after** (probes, planning): never CPU work inside a GPU loop.
5. **Results home in a visible tab:** `scp` without `-q` shows file, %, speed; home Wi-Fi does ~2-7 MB/min, so a 20 MB
   checkpoint takes 3-10 min: start downloads as soon as each file exists. Load-test each file on the Mac.
6. **Stop the Pod immediately** after the last file checks out (`cloud_podstop.sh`), and keep a hard ceiling timer
   (`sleep N; cloud_podstop.sh`) armed from the start in case the Mac or the agent is not there.

## Decisions that are yours

1. Provider: **decided 2026-12-09, RunPod** (the learner: free options such as Kaggle's ~30 GPU h/week save little money
   and cost setup time). RunPod's referral bonus needs a $10 load first and is usually $5; not a reason to choose.
2. GPU type (recommended: one RTX 4090 for the smoke test; A100 only if measured too small or slow).
3. Budget cap: the prepaid amount (suggested $10-25 to start, auto-top-up off), and a per-run ceiling.
4. Device changes: **decided and done 2026-12-09** (the shared helper, section 3).
5. Each upload of the code, each time.
6. The smoke-test rule in section 5.
