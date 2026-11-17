# little-jepa

From scratch, in my own words. I decide what and why; Claude writes the code in small
pieces that I read and predict before running.

## Goal
An agent that learns a world model from pictures only (SIGReg JEPA) and uses it to
reach goal pictures: 20/20 in the point-mass world first, then maze, then 2-joint arm.

## Current task
**Start with BOARD.md** (where I am, conclusions, open questions), then MILESTONE-1.md (the
current agent and the test toolkit, explained slowly). Next: the Two-Room world
(`docs/WORLD-TWO-ROOM.md`; I write `TwoRoomWorld.inner_wall`). Guided reading runs in its own session (`reading/PLAN.md`).

## Running
Python with torch: `.venv/bin/python` (this folder's own venv, git-ignored; or conda env `lerobot`).
Always run from this folder:
- tests: `.venv/bin/python -m pytest -q` (pytest.ini puts this folder on the path)
- a script: `PYTHONPATH=. .venv/bin/python experiments/<name>.py`

## Files
- `BOARD.md`: one page of what is decided and concluded (read first after time away)
- `MILESTONE-1.md`: the point-mass agent part by part, the TD critic in slow motion, the test toolkit
- `jepa/`: the agent and its world: `world.py`, `data.py`, `brain.py` (encoder, predictor, CEM),
  `cost.py` (cost terms + critic trainers), `agent.py`, `eval.py`,
  `my_sigreg.py` (my own SIGReg, copied from the course). Import as `from jepa.world import ...`
- `tests/`: shape and behaviour tests of `jepa/`
- `experiments/`: one script per experiment (E-numbers in docs/EXPERIMENTS.md); `run.py` = stories 1-2
- `docs/`: `EXPERIMENTS.md` (every experiment: question, result, conclusion), `IDEAS.md` (parking
  lot), `ARCHITECTURE.md` (what the parts are), `CONTRACTS.md` (shapes + 9 conventions),
  `STORIES.md` (who calls what, when, why)
- `reading/`: guided paper reading (its own session)
- `out/`: logs, pictures, cache (git-ignored)

## Done tasks
- 2026-10-28 Architecture designed and accepted -> docs/ARCHITECTURE.md
- 2026-10-29 Contracts + stories + skeletons with shape tests (λ = 1 measured)
