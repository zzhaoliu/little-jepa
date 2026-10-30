"""The Agent: given its parts, wires them together. Speaks numpy outside, torch inside.

Contract: CONTRACTS.md, section "Agent". See STORIES.md, stories 1, 2 and 4.
Convention 8: numpy crosses into torch ONLY in to_brain / to_world, at this door.
"""
import numpy as np
import torch
from data import cut_observations
from brain import sigreg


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
                 lam=1.0, n_dirs=64, lr=1e-3, arrive_dist=0.1, device="cpu"):
        """action_low, action_high: numpy (2,), from the world. lam: SIGReg weight (start 1).
        arrive_dist: latent distance below which the agent believes it has arrived (0.1 for
        now; to be calibrated against true distance)."""
        self.device = device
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

    def train(self, batches, steps, verbose=True, print_every=200, on_step=None):
        """batches: an iterator of (frames (B, 3, res, res), pushes (B, 2, 2)) numpy records.
        For each: cut_observations -> z_now, z_target (gradient through BOTH, convention 9)
        loss = MSE(predictor(z_now, push), z_target) + lam * sigreg(cat(z_now, z_target), dirs)
        -> log: dict of lists, keys "loss", "mse", "sigreg", "z_spread" (one value per step).
        verbose: print a line every print_every steps, so I can stop a run that looks wrong.
        on_step(step): optional, called after every step (e.g. to take snapshots of the map).
        """
        # optimizer built here, from whatever parts the agent has NOW (swaps stay correct);
        # a frozen part (requires_grad=False) never gets a gradient, so Adam skips it
        opt = torch.optim.Adam(list(self.encoder.parameters()) + list(self.predictor.parameters()), lr=self.lr)
        log = {"loss": [], "mse": [], "sigreg": [], "z_spread": []}
        for _ in range(steps):
            frames, pushes = next(batches)
            (now_f, now_p), (next_f, next_p), push = cut_observations(frames, pushes)
            z_now = self.encoder(to_brain(now_f, self.device), to_brain(now_p, self.device))
            z_target = self.encoder(to_brain(next_f, self.device), to_brain(next_p, self.device))
            mse = ((self.predictor(z_now, to_brain(push, self.device)) - z_target) ** 2).mean()
            D = z_now.shape[1]
            dirs = torch.nn.functional.normalize(torch.randn(D, self.n_dirs, device=self.device), dim=0)
            sr = sigreg(torch.cat([z_now, z_target]), dirs)          # fresh directions every step
            loss = mse + self.lam * sr
            opt.zero_grad(); loss.backward(); opt.step()
            for k, v in (("loss", loss), ("mse", mse), ("sigreg", sr), ("z_spread", z_now.std(0).mean())):
                log[k].append(v.item())
            if on_step is not None:
                on_step(len(log["loss"]))
            if verbose and (len(log["loss"]) % print_every == 0 or len(log["loss"]) == steps):
                print(f'step {len(log["loss"]):6d} | loss {log["loss"][-1]:9.5f} | mse {log["mse"][-1]:9.5f} | '
                      f'sigreg {log["sigreg"][-1]:9.5f} | z_spread {log["z_spread"][-1]:6.3f}')   # fixed widths: columns line up
        self._z_goal = None              # the encoder changed: the old z_goal is stale. Forget it,
        return log                       # so using it fails LOUDLY; give the order again
