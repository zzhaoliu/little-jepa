# little-jepa

From scratch, in my own words. I decide what and why; Claude writes the code in small
pieces that I read and predict before running.

## Goal
An agent that learns a world model from pictures only (SIGReg JEPA) and uses it to
reach goal pictures: 20/20 in the point-mass world first, then maze, then 2-joint arm.

## Current task
**Fill in the bodies, one class at a time: World -> Data -> Brain -> Agent.**
Claude writes, I watch and predict. A class is done when its tests pass
(`python -m pytest test_world.py -q`). Then: story 2 for real.

## Running
Python with torch: `.venv/bin/python` (this folder's own venv, git-ignored; or conda env `lerobot`).
Run from this folder, e.g. `.venv/bin/python -m pytest -q`.

## Files
- ARCHITECTURE.md (what the parts are), CONTRACTS.md (shapes + 9 conventions),
  STORIES.md (who calls what, when, why), IDEAS.md (parking lot)
- world.py, data.py, brain.py, agent.py + test_*.py (skeletons; 24 tests, all failing)
- EXPERIMENTS.md: every experiment, its question, result and conclusion
- my_sigreg.py (my own SIGReg, copied from the course), experiments/ (scripts; run with PYTHONPATH=.)

## Done tasks
- 2026-10-28 Architecture designed and accepted -> ARCHITECTURE.md
- 2026-10-29 Contracts + stories + skeletons with shape tests (λ = 1 measured)
