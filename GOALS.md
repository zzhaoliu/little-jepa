# Goals: what this project is for (2026-11-22)

Read this before choosing what to do next: every decision should serve a level below, and every level serves the one above it.

## The end product

**A framework: a system of approaches and methods for edge intelligence.** Physical
intelligence that learns how the world works from its own experience and runs on small, cheap
hardware. Something reliable enough to build value-creating applications on.

The main aim is **personal capability**: to understand and be able to build this myself.

(Beyond this: applications that create value. That is a separate, later goal, not this
project's concern.)

## The hierarchy

1. **The brain: JEPA architecture**
   1. A JEPA: encoder + predictor, self-supervise learning from experience.
   2. Planning with it: a planner/actor module scoring imagined futures with a learned critic.
   3. Training it: Jointly train encoder and predictor, currently implement SIGReg to prevent collapse.
   4. Learning that scales and generalises: play, learning from failures, curiosity as
      pre-training, transfer between worlds; later hierarchy (H-JEPA), touch and body sense,
      variable stiffness.
   5. Small enough to run in real time at the edge (Jetson Orin Nano Super).

2. **A ladder of worlds, one change at a time** (the training ground for 1)
   1. Point mass: done (docs/milestones/MILESTONE-1.md).
   2. Two-Room: done (docs/milestones/MILESTONE-2.md).
   3. Push-T: in progress (docs/worlds/PUSH-T.md). The world, data, agent (64x64 CNN), a fair
      comparison with DINO-WM, then one-change variants (touch, coasting, curiosity, stiffness).
   4. Planar arm, then the arm pushing an object.
   5. Realistic vision; a path from simulation to real hardware.

3. **Test beds** (where the framework proves itself; each could also become an application)
   1. The SO-101 arm: smooth, agile, useful motion on the Jetson; touch (FSR) and the servos'
      own readings (position, speed, load).
   2. The orchard and the cushion applications.

4. **A method that can be trusted** (what makes progress on 1-3 real)
   1. The learner decides what to test and why, and understands each part: slow explanations,
      first principles, the maths shown.
   2. Rules set before running; verify a diagnosis before a fix; check knobs and test validity;
      no score-chasing (MILESTONE-1 Part 3, MILESTONE-2 Part 4).
   3. The practical skills progress needs: diagnostics, profiling and compute, cloud and GPU
      when needed.

## How the levels connect

The worlds (2) grow the brain (1). The test beds (3) prove the brain on real problems. The
method (4) keeps every result trustworthy and turns it into the learner's own capability. The
end product is the framework itself, not any one world, robot or application.
