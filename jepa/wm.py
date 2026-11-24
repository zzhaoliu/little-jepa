"""World model for image worlds (Push-T bring-up baseline, 2026-11-23). Notation:

  o_t   frame at time t (C, H, W);  a_t   the move between o_t and o_{t+1};  D = latent size
  encoder     z_t = E(o_t)                         ONE frame, no move (E46: a move input let the
                                                   encoder skip the images: z = g(a))
  predictor   z^_{t+1} = P(z_{t-1}, z_t, a_{t-1}, a_t)   history of 2: velocity comes from the
                                                   latent pair; a_{t-1} is the target the pusher's
                                                   controller was following. Residual: P returns
                                                   z_t + MLP(...), so "nothing changes" is easy.
  loss        L = (1/D) ||P(z_{t-1}, z_t, a_{t-1}, a_t) - z_{t+1}||^2 + lam * SIGReg({z})
  k-step      chain P on its own outputs: z^(k)_{t+k}; e_k = mean (1/D)||z^(k)_{t+k} - z_{t+k}||^2
              / ((1/D) sum_d Var(z_d))

Why each piece (E46 diagnosis, docs/EXPERIMENTS.md):
  - conv blocks: Conv(k4, s2) -> GroupNorm(8) -> SiLU. Normalisation inside keeps activations in
    range; SiLU can't die outright (E46: up to 100% dead ReLU units).
  - NO normalisation on z: LayerNorm on z would force every z to length sqrt(D), which an
    isotropic Gaussian doesn't have, so it would fight SIGReg.
  - Adam lr 3e-4, gradient clipping at norm 1 (logged: how often it fires), full precision.
"""
import numpy as np
import torch
from jepa.brain import sigreg

H = 2                                                       # history length of the predictor


def conv_block(c_in, c_out):
    return [torch.nn.Conv2d(c_in, c_out, 4, stride=2, padding=1), torch.nn.GroupNorm(8, c_out), torch.nn.SiLU()]


class FrameEncoder(torch.nn.Module):
    """o_t (N, C, 64, 64) -> z_t (N, D). Four stride-2 conv blocks (64 -> 4), width x (1, 2, 4, 8)
    channels, then flatten -> Linear -> LayerNorm -> SiLU -> Linear -> z (no norm on z)."""

    def __init__(self, C=3, D=16, width=16, hidden=256, res=64, head="ln"):
        """head="ln": Linear -> LayerNorm -> SiLU -> Linear (bring-up). head="bn": LeWM's projector,
        Linear -> BatchNorm1d -> GELU -> Linear (2026-11-23; LeWM found LayerNorm at the encoder's
        output keeps SIGReg from working). Either way nothing normalises z itself."""
        super().__init__()
        layers, c = [], C
        for k in (1, 2, 4, 8):
            layers += conv_block(c, width * k); c = width * k
        self.conv = torch.nn.Sequential(*layers)
        norm, act = (torch.nn.LayerNorm(hidden), torch.nn.SiLU()) if head == "ln" else (torch.nn.BatchNorm1d(hidden), torch.nn.GELU())
        self.head = torch.nn.Sequential(torch.nn.Linear(c * (res // 16) ** 2, hidden), norm, act, torch.nn.Linear(hidden, D))

    def forward(self, o):
        return self.head(self.conv(o).flatten(1))


class HistPredictor(torch.nn.Module):
    """(z_{t-1}, z_t, a_{t-1}, a_t) -> z^_{t+1} = z_t + MLP(...)."""

    def __init__(self, D=16, hidden=256, action_dim=2):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(2 * D + 2 * action_dim, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, D))

    def forward(self, z_prev, z, a_prev, a):
        return z + self.net(torch.cat([z_prev, z, a_prev, a], 1))


class WorldModel:
    def __init__(self, C=3, D=16, width=16, hidden=256, lam=1.0, n_dirs=64, lr=3e-4, clip=1.0, device="cpu",
                 head="ln", head_hidden=None, fs=1):
        """fs: frameskip (2026-11-23, LeWM uses 5). One predictor step spans fs moves; its action is
        the fs moves concatenated (2 fs numbers), and frames are fs moves apart."""
        self.fs = fs
        self.enc = FrameEncoder(C, D, width, head_hidden or hidden, head=head).to(device)
        self.pred = HistPredictor(D, hidden, action_dim=2 * fs).to(device)
        self.D, self.lam, self.n_dirs, self.clip, self.device = D, lam, n_dirs, clip, device
        self.opt = torch.optim.Adam(list(self.enc.parameters()) + list(self.pred.parameters()), lr=lr)

    def encode(self, frames):
        """frames (B, T, C, H, W) -> z (B, T, D), each frame encoded alone."""
        B, T = frames.shape[:2]
        return self.enc(frames.flatten(0, 1)).view(B, T, -1)

    def rollout(self, z_prev, z, moves):
        """Chain the predictor on its own outputs. z_prev, z: (B, D); moves (B, K+1, 2) =
        a_{t-1}, a_t, ..., a_{t+K-1}. -> (B, K, D): z^_{t+1} .. z^_{t+K}."""
        out = []
        for k in range(1, moves.shape[1]):
            z_prev, z = z, self.pred(z_prev, z, moves[:, k - 1], moves[:, k])
            out.append(z)
        return torch.stack(out, 1)

    def train_mode(self, on=True):
        self.enc.train(on); self.pred.train(on)

    def step(self, frames, moves):
        """One training step on windows: frames (B, 3, C, H, W) = o_{t-1}, o_t, o_{t+1};
        moves (B, 2, 2) = a_{t-1}, a_t. -> dict of floats."""
        self.train_mode(True)
        z = self.encode(frames)
        pred = self.pred(z[:, 0], z[:, 1], moves[:, 0], moves[:, 1])
        mse = ((pred - z[:, 2]) ** 2).mean()
        dirs = torch.nn.functional.normalize(torch.randn(self.D, self.n_dirs, device=self.device), dim=0)
        sr = sigreg(z.flatten(0, 1), dirs)
        loss = mse + self.lam * sr
        self.opt.zero_grad(); loss.backward()
        gn = {name: float(torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters() if p.grad is not None)))
              for name, m in [("enc", self.enc), ("pred", self.pred)]}
        total = torch.nn.utils.clip_grad_norm_(list(self.enc.parameters()) + list(self.pred.parameters()), self.clip)
        self.opt.step()
        return dict(loss=loss.item(), mse=mse.item(), sigreg=sr.item(), grad_enc=gn["enc"], grad_pred=gn["pred"],
                    clipped=float(total > self.clip), z_spread=z.flatten(0, 1).std(0).mean().item())

    # ---------- checks ----------
    @torch.no_grad()
    def dead_units(self, frames):
        """Share of units in each conv block that are never ACTIVE (output never > 0 on any input).
        With SiLU a unit like that still passes a small negative signal and a gradient, so it is
        not dead as a ReLU would be; a high share still means wasted units. frames (N, C, H, W)."""
        self.train_mode(False)
        out, x = [], frames
        for layer in self.enc.conv:
            x = layer(x)
            if isinstance(layer, torch.nn.SiLU):
                out.append(float((x.amax(0) <= 0).float().mean()))
        return out

    @torch.no_grad()
    def k_step_error(self, frames, moves):
        """Held-out trajectories: frames (N, K+2, C, H, W) from o_{t-1}; moves (N, K+1, 2) from
        a_{t-1}. -> (e_1, e_K)."""
        self.train_mode(False)
        z = self.encode(frames)
        roll = self.rollout(z[:, 0], z[:, 1], moves)
        var = z.flatten(0, 1).var(0).mean()
        err = ((roll - z[:, 2:]) ** 2).mean((0, 2)) / var
        return float(err[0]), float(err[-1])


def latent_shape(z, D=None):
    """What does the cloud of z look like? -> dict:
    participation = (sum lambda)^2 / sum lambda^2 over the covariance eigenvalues lambda: how many
      dimensions z really uses (D for an isotropic cloud; 2 for a 2-D sheet).
    sigreg_over_floor: SIGReg on this sample / SIGReg of a true Gaussian sample of the same size
      (about 1 = Gaussian-shaped; 10+ = clearly not)."""
    z = torch.as_tensor(np.asarray(z), dtype=torch.float32)
    z = (z - z.mean(0)) / (z.std(0) + 1e-8)
    lam = torch.linalg.eigvalsh(torch.cov(z.T)).clamp(min=0)
    torch.manual_seed(0)
    dirs = torch.nn.functional.normalize(torch.randn(z.shape[1], 64), dim=0)
    floor = np.mean([sigreg(torch.randn_like(z), dirs).item() for _ in range(5)])
    return dict(participation=float(lam.sum() ** 2 / (lam ** 2).sum()), sigreg_over_floor=float(sigreg(z, dirs).item() / floor))


def to_blocks(frames, moves, fs):
    """Trajectories -> frameskip blocks. frames (N, L+1, ...), moves (N, L, 2) ->
    frames every fs-th (N, L//fs + 1, ...), moves grouped (N, L//fs, 2 fs)."""
    L = (moves.shape[1] // fs) * fs
    return frames[:, :L + 1:fs], moves[:, :L].reshape(moves.shape[0], L // fs, 2 * fs)

