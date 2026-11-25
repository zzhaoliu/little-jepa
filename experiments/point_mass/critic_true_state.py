"""E11: intrinsic cost + trained critic, on TRUE states, used by the oracle planner.
IC (immutable): 0 if within 0.05 of the goal AND speed < 0.05 ("arrived and still"), else 1.
TC (trained):   pushes until IC first becomes 0, learned from random walks (hindsight).
Compared on the 200 eval tasks with E10's Euclidean oracle (75%).
Run: PYTHONPATH=. python experiments/point_mass/critic_true_state.py"""
import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, run_episodes, score, report, OracleAgent, REACHED, STILL

torch.manual_seed(0)
W, T = PointMassWorld(seed=0), 30

# 1. explore: random walks of true states (3000 walks, 31 states each)
s = W.sample_states(3000); walk = [s]
for _ in range(T):
    a = W.sample_actions(len(s))
    for _ in range(W.ticks_per_act):
        s = W.step(s, a)
    walk.append(s)
walk = torch.from_numpy(np.stack(walk, 1))                     # (3000, T+1, 4)
still = walk[:, :, 2:].norm(dim=2) < STILL                      # where the walk was nearly still
still_w, still_t = still.nonzero(as_tuple=True)
print(f"{len(still_w)} nearly-still moments to use as goals")

# 2. hindsight labels: goal = a still moment (w, j); start = an earlier moment i;
#    label = pushes from i until IC first says "arrived and still"
def batch(n):
    k = torch.randint(0, len(still_w), (n,))
    w, j = still_w[k], still_t[k]
    i = (torch.rand(n) * (j + 1).float()).long()                # 0 <= i <= j
    goal = walk[w, j].clone(); goal[:, 2:] = 0
    seq = walk[w]                                               # (n, T+1, 4)
    arrived = ((seq[:, :, :2] - goal[:, None, :2]).norm(dim=2) < REACHED) & (seq[:, :, 2:].norm(dim=2) < STILL)
    t = torch.arange(T + 1)[None]
    arrived = arrived & (t >= i[:, None])                       # only from i onwards
    first = torch.where(arrived, t, torch.full_like(t, 10 ** 6)).min(dim=1).values
    return walk[w, i], goal, (first - i).float()

def train_critic(asymmetric):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(8, 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for step in range(5000):
        here, goal, k = batch(1024)
        err = k - net(torch.cat([here, goal], 1)).squeeze(1)      # > 0: critic said too FEW pushes
        wgt = torch.where(err < 0, 0.9, 0.1) if asymmetric else torch.ones_like(err)
        loss = (wgt * err ** 2).mean()                           # asymmetric: overestimates cost 9x
        opt.zero_grad(); loss.backward(); opt.step()
    here, goal, k = batch(20000)
    with torch.no_grad():
        p = net(torch.cat([here, goal], 1)).squeeze(1)
    print(f"critic {'asymmetric' if asymmetric else 'MSE':10s}: mean label {k.mean():.1f} pushes, "
          f"mean prediction {p.mean():.1f}, predicts above the label {(p > k).float().mean():.0%} of the time")
    return net

start, goal = make_tasks(200)
torch.manual_seed(0)
report("ORACLE + Euclidean cost (E10)", [score(run_episodes(OracleAgent(CEM()), start, goal), start, goal)])
for asym in [False, True]:
    net = train_critic(asym)
    cost = lambda z, g, net=net: net(torch.cat([z, g], 1)).squeeze(1)   # pushes-to-go, per imagined step
    torch.manual_seed(0)
    report(f"ORACLE + critic cost ({'asymmetric' if asym else 'MSE'})",
           [score(run_episodes(OracleAgent(CEM(cost=cost)), start, goal), start, goal)])
