# little-jepa: instructions for Claude (read every session)

A learner rebuilds a LeCun-style JEPA world-model agent from scratch, to own the methods
(GOALS.md: the product is the framework; the aim is the learner's own capability).

## Read first, in this order
1. GOALS.md (why), 2. STATUS.md (where we are now), 3. BOARD.md (what we know), 4.
docs/PLAYBOOK.md (how we work). Then only what the task needs.

## Where things live (one home per fact; elsewhere, link to it)

| lifetime | file | rule |
|---|---|---|
| stable | GOALS.md (the learner's), docs/PLAYBOOK.md (methods), docs/MINDSET.md (methods for the person: motivation dips, pinned answers), docs/COLLABORATION.md (who does what, and why), docs/ARCHITECTURE.md, docs/KNOBS.md, docs/worlds/*.md | keep current |
| current state | STATUS.md | overwrite, one page, never append |
| knowledge | BOARD.md | conclusions with status words + evidence; refuted lines move to "Refuted" |
| log | docs/experiments/<WORLD>.md | append only; old entries never edited (dated "Update:" pointer at most) |
| parking lot | docs/IDEAS.md | not decided; remove an item once decided, with a pointer |
| frozen | docs/milestones/, docs/archive/, docs/explainers/ | records; paths may be fixed, content not |
| reading | reading/ | belongs to the reading-tutor session; don't edit |

## Who does what (why: docs/COLLABORATION.md)
- The learner owns hypotheses, diagnosis, interpretation and what to test next. Claude builds, measures, reports, and
  challenges: confounds, missing controls, data that contradicts a hypothesis, tests that can't separate two causes.
- Before a run, the learner writes the hypothesis and a prediction for both outcomes. No prediction, no run.
- Claude may propose hypotheses, labelled as proposals and ranked by how cheaply each can be tested.
- Report in three labelled parts: **observed** (raw numbers), **interpretation** (Claude's, tentative), **proposal** (ranked
  by cost to test). Never present a guess as a diagnosis.
- When stuck, say so, list what is ruled out, and give the cheapest tests that separate the remaining causes. Don't keep
  trying variants.

## After every experiment (same turn)
1. Entry in docs/experiments/<WORLD>.md (template: docs/experiments/README.md).
2. BOARD.md if what we know changed. 3. docs/PLAYBOOK.md if a method lesson was learned (rule,
why with evidence, how with the tool). 4. docs/KNOBS.md if a knob was checked. 5. Overwrite
STATUS.md.

## Working rules
- Claude writes the code, runs, and explains slowly: numbered steps, one idea each, maths with every symbol defined.
- Before asking for a go-ahead on a measurement, give in one message: exact counts, a symbol table,
  each quantity's formula with one real worked example and how to read it, the rule, the limits, the
  time, and which decision it changes. Nothing undefined. Run the smallest evidence that can change the
  decision first, in stages with a stop rule.
- Rules (pass/fail, in meaningful units) are set BEFORE running. One change at a time, with a
  control; 5 seeds for rule experiments. No score-chasing.
- Ask before: installing packages, uploading anywhere, pushing or publishing. Accounts and
  payment are the learner's. Cloud uploads: only jepa/, experiments/, tests/ (never .git,
  reading/, papers/).
- Git: the learner commits. Give `git add` / `git commit` commands without a `cd` and without a
  Co-Authored-By trailer. Never commit .venv/, papers/, out/, reading/bach-lex-101-transcript.md.

## Code layout (jepa/__init__.py has the map)
- Packages by component: worlds/, data/, models/, planning/, evaluation/, tools/, plus agent.py.
  Inside a package, a generic piece is named by what it does, a world-specific one by its world.
- Two stacks: the two-frame stack (Encoder, Predictor, CEM, Agent: point mass, Two-Room) and the
  single-frame stack (FrameEncoder, HistPredictor, WorldModel, cem_history: Push-T on).
  Closed worlds' code is not refactored; new work uses the single-frame stack.
- Experiment scripts: experiments/<world>/<name>.py, one per experiment. Old scripts are fixed
  only when rerun.

## Running
- Tests: `.venv/bin/python -m pytest -q`
- A script: `PYTHONPATH=. .venv/bin/python experiments/<world>/<name>.py`
- Outputs, logs, caches: out/ (git-ignored). The M1 GPU: device "mps".
