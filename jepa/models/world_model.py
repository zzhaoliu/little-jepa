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

Why each piece (E46 diagnosis, docs/experiments/):
  - conv blocks: Conv(k4, s2) -> GroupNorm(8) -> SiLU. Normalisation inside keeps activations in
    range; SiLU can't die outright (E46: up to 100% dead ReLU units).
  - NO normalisation on z: LayerNorm on z would force every z to length sqrt(D), which an
    isotropic Gaussian doesn't have, so it would fight SIGReg.
  - Adam lr 3e-4, gradient clipping at norm 1 (logged: how often it fires), full precision.
"""
import numpy as np
import torch
from jepa.models.sigreg import sigreg
from jepa.models.encoders import FrameEncoder
from jepa.models.predictors import HistPredictor

H = 2                                                       # history length of the predictor




class WorldModel:
    def __init__(self, C=3, D=16, width=16, hidden=256, lam=1.0, n_dirs=64, lr=3e-4, clip=1.0, device="cpu",
                 head="ln", head_hidden=None, fs=1, predictor="hist", sigreg_kind="ours", optim="adam", wd=0.0, res=64, pool=None,
                 a_mean=None, a_std=None):
        """fs: frameskip (2026-11-23, LeWM uses 5). One predictor step spans fs moves; its action is
        the fs moves concatenated (2 fs numbers), and frames are fs moves apart."""
        self.fs = fs
        self.enc = FrameEncoder(C, D, width, head_hidden or hidden, res=res, head=head, pool=pool).to(device)   # res, pool: E53 item 28
        self.kind = predictor                                     # "hist" (ours) or "lewm" (E53: LeWM's transformer predictor)
        if predictor == "lewm":                                   # windows of 4 frames, 3 moves; predicts frames 1..3 from 0..2
            from jepa.models.lewm_predictor import LeWMPredictor
            self.pred = LeWMPredictor(D, num_frames=3, action_dim=2 * fs).to(device)
        elif predictor == "hist_emb":                             # E53 item 33: moves z-scored (a_mean, a_std) and embedded
            from jepa.models.predictors import HistEmbPredictor
            self.pred = HistEmbPredictor(D, hidden, action_dim=2 * fs, a_mean=a_mean, a_std=a_std).to(device)
        else:
            self.pred = HistPredictor(D, hidden, action_dim=2 * fs).to(device)
        self.D, self.lam, self.n_dirs, self.clip, self.device = D, lam, n_dirs, clip, device
        params = list(self.enc.parameters()) + list(self.pred.parameters())
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd) if optim == "adamw" else torch.optim.Adam(params, lr=lr)
        self.sigreg_kind = sigreg_kind                            # "ours" or "lewm" (E53 cheap half: LeWM's SIGReg, over (T, B, D))
        if sigreg_kind == "lewm":
            from jepa.models.lewm_predictor import LeWMSIGReg
            self.lewm_sigreg = LeWMSIGReg(num_proj=n_dirs).to(device)

    def encode(self, frames):
        """frames (B, T, C, H, W) -> z (B, T, D), each frame encoded alone."""
        B, T = frames.shape[:2]
        return self.enc(frames.flatten(0, 1)).view(B, T, -1)

    def rollout(self, z_prev, z, moves):
        """Chain the predictor on its own outputs. z_prev, z: (B, D); moves (B, K+1, 2) =
        a_{t-1}, a_t, ..., a_{t+K-1}. -> (B, K, D): z^_{t+1} .. z^_{t+K}."""
        assert self.kind in ("hist", "hist_emb"), "rollout is written for HistPredictor"
        out = []
        for k in range(1, moves.shape[1]):
            z_prev, z = z, self.pred(z_prev, z, moves[:, k - 1], moves[:, k])
            out.append(z)
        return torch.stack(out, 1)

    def train_mode(self, on=True):
        self.enc.train(on); self.pred.train(on)

    def step(self, frames, moves, stats=True):
        """One training step on windows: frames (B, 3, C, H, W) = o_{t-1}, o_t, o_{t+1};
        moves (B, 2, 2) = a_{t-1}, a_t. -> dict of floats. stats=False (2026-12-08, speed): the same update, but no
        logging numbers are read back from the GPU (each read makes the CPU wait); returns None. About 20% faster."""
        self.train_mode(True)
        z = self.encode(frames)
        if self.kind == "lewm":                                   # frames (B, 4, ...), moves (B, 3, 2): LeWM's loss on all 3 targets
            mse = ((self.pred(z[:, :3], moves) - z[:, 1:]) ** 2).mean()
        else:
            pred = self.pred(z[:, 0], z[:, 1], moves[:, 0], moves[:, 1])
            mse = ((pred - z[:, 2]) ** 2).mean()
        if self.sigreg_kind == "lewm":
            sr = self.lewm_sigreg(z.transpose(0, 1))
        else:
            dirs = torch.nn.functional.normalize(torch.randn(self.D, self.n_dirs, device=self.device), dim=0)
            sr = sigreg(z.flatten(0, 1), dirs)
        loss = mse + self.lam * sr
        self.opt.zero_grad(); loss.backward()
        if not stats:
            torch.nn.utils.clip_grad_norm_(list(self.enc.parameters()) + list(self.pred.parameters()), self.clip)
            self.opt.step(); return None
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

