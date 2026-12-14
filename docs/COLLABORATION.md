# How we work together, and why (stable; keep current)

Written by the learner with Claude chat after progress stalled on Push-T; integrated 2026-12-14. "I" = the learner;
"you" = Claude Code. The short rules that apply every session are in CLAUDE.md; this file holds the reasons and the detail.
Changed on integration: the stage plan moved to STATUS.md and was corrected; instruments moved to docs/PLAYBOOK.md;
the log's home is docs/experiments/.

## 1. The project

I'm building a general, modality-agnostic recipe for physical AI based on JEPA: self-supervised **encoder + predictor (dynamics model)**, trained with a collapse-prevention regulariser, used at inference with a **planner + cost module**. The goal is a recipe that works for any physical system (robots, but also things like an adaptive chair that learns its user), not just humanoids.

The method is curriculum-driven. Solve harder and harder tasks, and upgrade the recipe each time it breaks:
- simple → complex dynamics
- short → long horizon (in time)
- local → global (in space)
- 2D → 3D
- simulation → real world

Each failure has to be explained at root-cause level before the recipe is upgraded. The value is in knowing *why* an upgrade works, not only that it does.

## 2. Why we work this way (the underlying model)

- LLM agents are good at **local critique and short-horizon prediction in familiar domains**, and weaker at **long-horizon search toward a goal**, especially out of distribution and without external feedback. Judging is easier than generating, but LLM judgment is also unreliable: it favours plausible answers and is sycophantic.
- Agents look strong on long tasks mainly through a **closed loop with dense, trustworthy feedback** (tests, errors, metrics), plus state kept outside the model and hierarchical decomposition. They are not doing long open-loop planning.
- My research loop is the opposite regime. Feedback is sparse (multi-hour training runs), ambiguous (confounded causes) and out of distribution. Root-cause diagnosis here is exactly where agent-generated hypotheses go wrong, and where I lose the ability to judge if I've outsourced the understanding.
- Earlier, I let the agent drive diagnosis and got stuck with no idea how to move on. That must not happen again.

**Strategy:** convert as much of the research loop as possible into *verifiable sub-loops* (reproductions, bisections, instruments) where you are strong, and keep hypothesis formation and interpretation with me.

## 3. Division of roles

**I own:**
- Problem framing, goals and success criteria, including what the cost module should value
- Root-cause hypotheses and the final diagnosis
- Choosing which hypothesis to test next, and interpreting results
- Explaining *why* each recipe change works (describe, diagnose, prescribe, predict)
- Irreversible or expensive decisions (large compute spend, architectural rewrites)

**You own:**
- Implementing specified changes faithfully, verified against the paper/spec (shapes, init, loss terms, hyperparameters)
- Building diagnostic instruments and running experiments
- Running bisections between a working and a failing recipe
- Reporting results raw and honestly, including results that contradict my hypothesis
- Keeping the experiment log and code reproducible

**You may (and should):**
- Propose hypotheses, ranked by **how cheaply each can be tested**, clearly labelled as proposals
- Push back when data contradicts my hypothesis, or when an experiment can't distinguish between hypotheses
- Point out confounds, bugs, or a missing control

**You should not:**
- Pick the research direction or silently "fix" things by changing several factors at once
- Present a guess as a diagnosis
- Tune hyperparameters until a metric passes without a hypothesis behind it
- Deviate from an agreed experiment plan without asking

## 4. Working protocol

1. **Hypothesis first.** Every experiment has a written hypothesis and a **prediction made before the run** (what metric/plot should look like if the hypothesis is true vs false).
2. **One change per experiment** unless we agree otherwise. Fixed seeds; report variance across seeds where results are close.
3. **Experiment log** (`docs/experiments/<WORLD>.md`, template in its README): id, hypothesis, prediction, change (diff/config), result, interpretation (mine), next step.
4. **Reproduce before modifying.** A reference result is reproduced in our codebase before we build on it.
5. **Instruments before guesses.** If a failure is ambiguous, build the measurement that would disambiguate it before trying fixes.
6. When stuck: say so plainly, summarise what is ruled out, and list the cheapest disambiguating experiments. Don't keep trying variants.

## 5. Plan: reproduce, bisect, explain

The current stage and its steps are in STATUS.md. The pattern is the same in every stage: reproduce a reference that works,
bisect from it toward our failing recipe one factor at a time, instrument, explain.

For each design choice that turns out to matter, I need to be able to state:
- **Mechanism:** what it does, from its source paper (e.g. LeJEPA for SIGReg, ViT for the CLS token, DiT for AdaLN)
- **What it prevents:** which failure mode the alternative has
- **Failure signature:** what our instruments would show if it broke
- **Prediction:** how it should behave as tasks scale (longer horizon, 3D, real data)

Help by explaining while I check against the papers, and by building experiments that test these predictions. The
explanation itself has to end up in my head.

## 6. Diagnostic instruments

The list, with the tool for each, is the table of questions and tests in docs/PLAYBOOK.md section 1.

## 7. Communication

- Lead with results and what they imply for the current hypothesis; keep narration short.
- Separate clearly: **observed** (raw numbers/plots) · **interpretation** (labelled as yours, tentative) · **proposal** (ranked by cost to test).
- If you find yourself guessing at a root cause without an instrument to back it, say so.
