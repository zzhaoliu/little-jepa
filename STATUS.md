# Status (overwritten, never appended; last update 2026-11-24)

**World:** Push-T (world 3; docs/worlds/PUSH-T.md). Point mass and Two-Room are closed
(docs/milestones/).

**Current question:** why does our JEPA latent not encode the T's angle, when LeWM's does?
Without the angle no model can plan to a T pose.

**Last result (E49, 2026-11-23):** frameskip 5, a "turning" explorer, 5x data, and all three
together: the angle is still absent (probe error about 88-90 degrees, i.e. none). Together they
even lost the T position. The turning explorer did not make the T turn more, so purposeful
rotation is untested. Planning: 0-6% success, 2-16% T only, every model so far.
(docs/experiments/PUSH-T.md; conclusions in BOARD.md 1F)

**Next, the learner's choice:**
1. Recommended: reproduce LeWM (their code, their data, a cloud GPU); if its latent has the
   angle, bisect toward our setup (data, resolution, encoder, predictor, length). Check first:
   dataset size vs the connection; Modal account.
2. Scripted expert data in our simulator (pushes and turns the T toward random goal poses),
   one change.
3. Much longer training (100k+ steps; about 4 h on the M1).
4. Encoder-side: masked prediction, or a task signal into the encoder.

**Waiting on:** the learner's choice above; the Modal account (then: install the client, the
learner runs `modal setup`, benchmark).

**Housekeeping:** 2026-11-24 reorganisation of docs and code (PLAYBOOK section 9).
