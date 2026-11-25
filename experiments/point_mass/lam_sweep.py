import sys, numpy as np, torch
from jepa.models.sigreg import sigreg
RES, K, D = 32, 5, 16
def step(s, a, f=0.8, dt=0.1):
    p, v = s[:, :2], s[:, 2:]; v = v*f + np.clip(a, -1, 1)*dt; p = p + v*dt
    hit = (p < 0) | (p > 1); return np.hstack((np.clip(p, 0, 1), np.where(hit, 0, v)))
def hold(s, a):
    for _ in range(K): s = step(s, a)
    return s
def render(s):
    y, x = np.mgrid[0:RES, 0:RES]/(RES-1); sd = 1/(RES-1)
    d2 = (x[None]-s[:, 0, None, None])**2 + (y[None]-s[:, 1, None, None])**2
    return np.exp(-d2/(2*sd**2)).astype(np.float32)
def make(n, rng):
    s0 = np.hstack((rng.uniform(0, 1, (n, 2)), rng.uniform(-0.5, 0.5, (n, 2))))
    p, q = rng.uniform(-1, 1, (n, 2)), rng.uniform(-1, 1, (n, 2))
    s1 = hold(s0, p); s2 = hold(s1, q)
    F = np.stack([render(s0), render(s1), render(s2)], 1)
    return F, p.astype(np.float32), q.astype(np.float32), s1.astype(np.float32)
rng = np.random.default_rng(0)
F, P, Q, S = [torch.tensor(x) for x in make(30000, rng)]
Ft, Pt, Qt, St = [torch.tensor(x) for x in make(3000, rng)]
def enc_in(F, a, i): return torch.cat([F[:, i:i+2].flatten(1), a], 1)
def r2(z, y):
    Z = torch.cat([z, torch.ones(len(z), 1)], 1); w = torch.linalg.lstsq(Z[:2000], y[:2000]).solution
    pr = Z[2000:] @ w; yy = y[2000:]
    return (1 - ((pr-yy)**2).sum(0)/((yy-yy.mean(0))**2).sum(0)).numpy().round(2)
for lam in [0.0, 0.1, 1.0, 10.0, 10000.0]:
    torch.manual_seed(0)
    enc = torch.nn.Sequential(torch.nn.Linear(2*RES*RES+2, 256), torch.nn.ReLU(), torch.nn.Linear(256, D))
    pred = torch.nn.Sequential(torch.nn.Linear(D+2, 128), torch.nn.ReLU(), torch.nn.Linear(128, D))
    opt = torch.optim.Adam(list(enc.parameters())+list(pred.parameters()), 1e-3)
    for it in range(3000):
        i = torch.randint(0, len(F), (256,))
        z, zt = enc(enc_in(F[i], P[i], 0)), enc(enc_in(F[i], Q[i], 1))
        dirs = torch.nn.functional.normalize(torch.randn(D, 64), dim=0)
        mse = ((pred(torch.cat([z, Q[i]], 1)) - zt)**2).mean()
        sr = sigreg(torch.cat([z, zt]), dirs)
        loss = mse + lam*sr; opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        z = enc(enc_in(Ft, Pt, 0)); dims_used = int((z.std(0) > 0.05*z.std(0).max()).sum())
        rr = r2(z, St)
    print(f'lambda {lam:>7}: mse {mse.item():.4f} sigreg {sr.item():.4f} | probe R2 x {rr[0]} y {rr[1]} vx {rr[2]} vy {rr[3]} | spread {z.std(0).mean():.2f}')
