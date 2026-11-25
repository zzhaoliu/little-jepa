# little-jepa

A JEPA world-model agent built from scratch, in my own words: it learns how a world works from
pictures and its own actions (encoder + predictor, SIGReg), then plans in its latent space to
reach goal pictures. I decide what to test and why; Claude writes the code in small pieces that
I read. Why it exists: GOALS.md.

## Where to start
- **STATUS.md**: where the project is right now (one page).
- **BOARD.md**: what is concluded and what is open.
- **docs/PLAYBOOK.md**: the methods and lessons (the project's real product).
- **docs/milestones/**: each closed world, explained slowly (point mass, Two-Room).

## Running
Python with torch from this folder's venv (git-ignored), always from this folder:
- tests: `.venv/bin/python -m pytest -q`
- an experiment: `PYTHONPATH=. .venv/bin/python experiments/<world>/<name>.py`

## Layout
- `jepa/`: the library, by component (map in `jepa/__init__.py`): `worlds/` (point_mass,
  two_room, push_t), `data/`, `models/` (sigreg, encoders, predictors, world_model),
  `planning/` (cem, costs, critics), `agent.py`, `evaluation/`, `tools/` (diagnostics, viewer).
- `experiments/<world>/`: one script per experiment (E-numbers in docs/experiments/).
- `tests/`: tests of `jepa/`.
- `docs/`: `PLAYBOOK.md`, `ARCHITECTURE.md` (the design now), `KNOBS.md` (every setting and
  whether it was checked), `IDEAS.md` (parking lot), `worlds/` (one sheet per world),
  `experiments/` (one log per world), `milestones/`, `explainers/` (slow explanations),
  `archive/` (retired design docs, frozen).
- `reading/`: guided paper reading (its own session).
- `out/`: logs, pictures, caches (git-ignored).
