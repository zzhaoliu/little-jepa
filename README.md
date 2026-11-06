# little-jepa

From scratch, in my own words. I decide what and why; Claude writes the code in small
pieces that I read and predict before running.

## Goal
An agent that learns a world model from pictures only (SIGReg JEPA) and uses it to
reach goal pictures: 20/20 in the point-mass world first, then maze, then 2-joint arm.

## Current task
**Hierarchy (from 2026-11-07): reading first.** HWM and H-JEPA (`papers/`), then finish
LeCun's position paper. Decide the design from them before any code.
Where we stand: E13 agent (hindsight critic on z) reaches ~89% of 200 tasks; ~half the
remaining wall pins come from the learned imagination (E25). See EXPERIMENTS.md, IDEAS.md.
Done before: all class bodies (World, Data, Brain, Agent), stories 1-2, E1-E25.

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
