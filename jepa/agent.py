"""The Agent: given its parts, wires them together. Speaks numpy outside, torch inside.

Contract: docs/archive/CONTRACTS.md, section "Agent". See docs/archive/STORIES.md, stories 1, 2 and 4.
Convention 8: numpy crosses into torch ONLY in to_brain / to_world, at this door.
"""
import numpy as np
import torch
from jepa.models.sigreg import sigreg


WM_STEPS = 48000   # default world-model (JEPA) training steps, decided 2026-11-20 after E42
                   # (3k until E41 was under-trained; 48k: 93.7% reached, seed spread 1.5 points).
                   # Older experiment scripts keep their own numbers so they still reproduce.


def to_brain(x, device):
    """numpy -> torch float32 on device. The ONLY way in."""
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)


def to_world(x):
    """torch -> numpy float32 on cpu. The ONLY way out."""
    return x.detach().cpu().numpy().astype(np.float32)


class Agent:
    """Given an encoder, predictor and planner; any of them can be swapped later
    (e.g. agent.planner = CEM(horizon=20)).

    Remembers ONLY the last push it sent: it is the push between the two frames the
    world will return next, so it completes the next observation (convention 3).
    """

    def __init__(self, encoder, predictor, planner, action_low, action_high,
                 lam=1.0, n_dirs=64, lr=1e-3, arrive_dist=0.1, device="cpu", amp=None):
        """action_low, action_high: numpy (2,), from the world. lam: SIGReg weight (start 1).
        arrive_dist: latent distance below which the agent believes it has arrived (0.1 for
        now; to be calibrated against true distance).
        amp: None, "fp16" or "bf16": run encoder and predictor in half precision during
        training (about 2x faster on a GPU; 2026-11-22 benchmark). Losses and SIGReg stay float32."""
        self.device, self.amp = device, amp
        self.encoder, self.predictor, self.planner = encoder.to(device), predictor.to(device), planner
        self.low, self.high = to_brain(action_low, device), to_brain(action_high, device)
        self.lam, self.n_dirs, self.lr, self.arrive_dist = lam, n_dirs, lr, arrive_dist
        self.last_push = None        # the agent's only changing memory (N, 2)
        self._z_goal = None          # set by receive_goal(): only the abstract goal, torch, inside
        self._z_now = None           # set by observe()

    def reset(self, n=1):
        """New episode for n dots: forget the last push (zeros = "standing still") AND the
        old goal and what it last saw. A new episode needs a new order: receive_goal()."""
        self.last_push = torch.zeros(n, 2, device=self.device)
        self._z_goal = self._z_now = None

    def receive_goal(self, goal_frame):
        """Receive the order. goal_frame (N, res, res) numpy -> nothing.
        Only the abstract z_goal is remembered, not the picture."""
        g = to_brain(goal_frame, self.device)
        with torch.no_grad():                    # "there, still" = goal_frame twice + zero push
            self._z_goal = self.encoder(torch.stack([g, g], dim=1), torch.zeros(len(g), 2, device=self.device))

    def observe(self, frames):
        """LOOK. frames (N, 2, res, res) numpy -> nothing. obs = (frames, remembered push)."""
        with torch.no_grad():                    # looking never trains
            self._z_now = self.encoder(to_brain(frames, self.device), self.last_push)

    def judge_distance(self):
        """JUDGE: how far am I (last observe) from the goal, in latent space. numpy (N,).
        The agent's belief, not the truth. Also used to CALIBRATE arrive_dist."""
        assert self._z_goal is not None, "no goal: call receive_goal() (after reset() or train())"
        return to_world((self._z_now - self._z_goal).norm(dim=1))

    def arrived(self):
        """The agent's own judgment: numpy bool (N,). Checked BEFORE planning."""
        return self.judge_distance() < self.arrive_dist

    def plan(self):
        """THINK: planner on the observed z -> push (N, 2) numpy. Remembers it.
        Dots that have arrived get a zero push (they stop pushing)."""
        push = self.planner(self._z_now, self._z_goal, self.predictor, self.low, self.high)
        push[to_brain(self.arrived(), self.device).bool()] = 0
        self.last_push = push
        return to_world(push)

    def train(self, batches, steps, verbose=True, print_every=200, on_step=None, log=None):
        """batches: an iterator of (frames (B, P+1, res, res), pushes (B, P, 2)) numpy records.
        Observation t = frames [t-1, t] + the push between them, t = 1..P; z_t = encoder(obs t)
        (gradient through ALL, convention 9). Chain of K = P - 1 steps: the predictor starts
        from z_1 and continues on ITS OWN outputs; step k is compared with z_{1+k}.
        loss = mean over k of MSE(prediction k, z_{1+k}) + lam * sigreg(all z, dirs)
        (P = 2: the plain one-step loss, exactly as before.)
        -> log: dict of lists, keys "loss", "mse", "sigreg", "z_spread" (one value per step).
        verbose: print a line every print_every steps, so I can stop a run that looks wrong.
        on_step(step): optional, called after every step (e.g. to take snapshots of the map);
          returning True stops training (early stopping).
        log: optional dict to fill instead of a new one (so on_step can read the curve so far).
        """
        # optimizer built here, from whatever parts the agent has NOW (swaps stay correct);
        # a frozen part (requires_grad=False) never gets a gradient, so Adam skips it
        opt = torch.optim.Adam(list(self.encoder.parameters()) + list(self.predictor.parameters()), lr=self.lr)
        if log is None:
            log = {}
        for k in ("loss", "mse", "sigreg", "z_spread"):
            log.setdefault(k, [])
        for _ in range(steps):
            frames, pushes = next(batches)
            frames, pushes = to_brain(frames, self.device), to_brain(pushes, self.device)
            half = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(self.amp)
            with torch.autocast(device_type=str(self.device).split(":")[0], dtype=half or torch.float32,
                                enabled=half is not None):
                z = [self.encoder(frames[:, t - 1:t + 1], pushes[:, t - 1])
                     for t in range(1, pushes.shape[1] + 1)]        # z_1 .. z_P
                preds, pred = [], z[0]
                for k in range(1, len(z)):                             # chain: own outputs as input
                    pred = self.predictor(pred, pushes[:, k]); preds.append(pred)
            z = [x.float() for x in z]
            mse = sum(((p.float() - z[k + 1]) ** 2).mean() for k, p in enumerate(preds)) / (len(z) - 1)   # every step, equal weight
            z_now = z[0]
            D = z_now.shape[1]
            dirs = torch.nn.functional.normalize(torch.randn(D, self.n_dirs, device=self.device), dim=0)
            sr = sigreg(torch.cat(z), dirs)                            # fresh directions every step
            loss = mse + self.lam * sr
            opt.zero_grad(); loss.backward(); opt.step()
            for k, v in (("loss", loss), ("mse", mse), ("sigreg", sr), ("z_spread", z_now.std(0).mean())):
                log[k].append(v.item())
            if on_step is not None and on_step(len(log["loss"])):    # True = stop (early stopping)
                break
            if verbose and (len(log["loss"]) % print_every == 0 or len(log["loss"]) == steps):
                print(f'step {len(log["loss"]):6d} | loss {log["loss"][-1]:9.5f} | mse {log["mse"][-1]:9.5f} | '
                      f'sigreg {log["sigreg"][-1]:9.5f} | z_spread {log["z_spread"][-1]:6.3f}')   # fixed widths: columns line up
        self._z_goal = None              # the encoder changed: the old z_goal is stale. Forget it,
        return log                       # so using it fails LOUDLY; give the order again
