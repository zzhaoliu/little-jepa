# Guided reading (from 2026-11-12)

Goal: the ideas in these papers become second nature, so working memory is free for new
ideas. Not "finish the papers".

PDFs: `~/Projects/JEPA-WM/papers/`. Page numbers below are PDF pages.

## Order, and why this order

Each lesson uses only ideas from earlier lessons or from our own code and experiments.

| #  | Read                                   | Pages        | The question it answers                                  | Status |
|----|----------------------------------------|--------------|----------------------------------------------------------|--------|
| 1  | LeWM, Sec. 3 (+ Fig. 1, 4, Alg. 1)     | 4-7          | What did we build? (LeWM is our project at full size)    | next   |
| 2  | Position paper: prologue, intro, Sec. 2 | 1-9          | What are the modules of an intelligent agent, and why?    |        |
| 3  | Position paper Sec. 3.1-3.4            | 9-16         | How the agent acts: Mode 1 / Mode 2, cost = IC + TC, critic |      |
| 4  | Position paper Sec. 4.1-4.3            | 16-24        | Energy-based models, latent variables, contrastive vs regularized |  |
| 5  | Position paper Sec. 4.4-4.5            | 24-29        | JEPA, and how to stop it collapsing (SIGReg's ancestors)  |        |
| 6  | Position paper Sec. 4.6-4.7            | 29-32        | The original H-JEPA idea and hierarchical planning        |        |
| 7  | HWM, Sec. 1-2, 4.1, 4.3-4.4            | 1-4, 8-10    | Hierarchy version 1: two timescales, one latent space     |        |
| 8  | H-JEPA, Sec. 2-4.2                     | 2-8          | Hierarchy version 2: each level has its own latent space  |        |
| 9  | H-JEPA Sec. 4.3 + App. L               | 8-9, 35-38   | Slow-feature collapse, and the inverse-dynamics fix (R3)  |        |
| 10 | Position paper Sec. 4.8-6, 8           | 32-39, 43-46 | Uncertainty, memory, actor, configurator, what's missing  |        |

Later, when available: Platonic Representation paper (Balestriero & LeCun) for language goals.

## How each lesson runs

1. **Before reading** (Claude): what question the section answers; 3-5 new terms, each tied
   to something in our code or experiments; what to skip.
2. **Read** (you): only those pages. Mark anything unclear with "?" and move on.
3. **Recall** (you): answer the 2-3 check questions in your own words, without looking.
   Short answers are fine.
4. **Fill gaps** (Claude): check the answers, then rebuild what was missing as a numbered chain.
5. **Card**: a 5-line summary goes into `cards.md`. That file is the growing mental model.

Why recall instead of re-reading: explaining in your own words is what makes an idea
automatic. Re-reading makes it feel familiar without making it usable.
