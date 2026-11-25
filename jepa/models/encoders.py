"""Encoders: pictures -> z. torch float32, batch-first.

Two families, one per stack (docs/ARCHITECTURE.md):
  two-frame encoders (point mass, Two-Room; E1-E45): obs = 2 frames + the push between them
    Encoder       MLP on raw pixels (32x32)
    CNNEncoder    conv stack on 2 stacked frames + push (first Push-T try; superseded by E46:
                  the push input let it skip the images)
  single-frame encoder (Push-T, from E46): z_t = E(o_t), ONE frame, no push
    FrameEncoder  4 conv blocks (conv_block) + MLP head; head "ln" or LeWM's "bn" projector
"""
import torch


class Encoder(torch.nn.Module):
    """observation -> z.   frames (N, 2, res, res) + prev_push (N, 2) -> z (N, D).

    Start: an MLP on the flattened frames with prev_push appended (what the λ sweep used).
    """

    def __init__(self, res=32, D=16, hidden=256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 * res * res + 2, hidden), torch.nn.ReLU(),   # 2 frames + push in
            torch.nn.Linear(hidden, D))                                    # z out

    def forward(self, frames, prev_push):
        return self.net(torch.cat([frames.flatten(1), prev_push], dim=1))  # (N, 2*res*res + 2) -> (N, D)


class CNNEncoder(torch.nn.Module):
    """observation -> z, for image worlds (Push-T, 2026-11-22).
    frames (N, 2, C, H, W) [before, now] + prev_push (N, 2) -> z (N, D).

    The two frames are stacked along the channels (2C in). Four convolutions, each halving the
    image (kernel 4, stride 2): 64 -> 32 -> 16 -> 8 -> 4, with `width` x (1, 2, 4, 8) channels
    (the shape DreamerV3 uses for 64x64; width is a knob, to be searched with learning curves).
    Then flatten, append the push, and an MLP to z. A convolution uses the same small filter
    everywhere: a shape looks the same wherever it is, which an MLP must learn per position."""

    def __init__(self, C=3, D=16, width=32, hidden=256, action_dim=2, res=64):
        super().__init__()
        layers, c_in = [], 2 * C
        for k in (1, 2, 4, 8):
            layers += [torch.nn.Conv2d(c_in, width * k, 4, stride=2, padding=1), torch.nn.ReLU()]
            c_in = width * k
        self.conv = torch.nn.Sequential(*layers)
        flat = c_in * (res // 16) ** 2
        self.head = torch.nn.Sequential(torch.nn.Linear(flat + action_dim, hidden), torch.nn.ReLU(),
                                        torch.nn.Linear(hidden, D))

    def forward(self, frames, prev_push):
        x = frames.flatten(1, 2)                                            # (N, 2C, H, W)
        return self.head(torch.cat([self.conv(x).flatten(1), prev_push], dim=1))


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
