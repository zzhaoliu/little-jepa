"""little-jepa: a JEPA world-model agent, built from scratch. Layout (docs/ARCHITECTURE.md):

  worlds/      one file per world: point_mass, two_room, push_t
  data/        how experience is collected: random_walks (sim worlds with step()), push_t (explorer)
  models/      the learned parts: sigreg, encoders, predictors, world_model (training loop)
  planning/    cem (planners), costs (cost terms), critics (learned costs + trainers)
  agent.py     the two-frame Agent (point mass, Two-Room)
  evaluation/  task sets and scoring: reaching (point mass, Two-Room), push_t
  tools/       diagnostics (training checks, probes, rank tests), viewer (episode player), device (cuda/mps/cpu)
"""
