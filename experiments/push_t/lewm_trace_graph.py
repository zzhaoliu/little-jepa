"""Draw LeWM's planning path (JEPA.get_cost) as a traced graph, with random weights.

Shapes do not depend on the weights, so no checkpoint is needed. Sizes as in the Push-T eval:
B = 1 environment, S = 300 candidate plans, H = 1 observed frame, T = 5 action blocks,
action = 2 numbers x frameskip 5 = 10, D = 192.

Runs with LeWM's venv (it has stable_pretraining for the ViT), from this folder:
  PYTHONPATH=. ~/Projects/le-wm/.venv/bin/python experiments/push_t/lewm_trace_graph.py
Writes out/trace/lewm_get_cost{,_deep}.{dot,svg} and prints the graph as text.
"""
import importlib.util
import os
from functools import partial

import torch

from jepa.tools.trace_graph import Trace

LEWM = os.path.expanduser("~/Projects/le-wm")


def load(name, path):
    """Load a LeWM file under its own name (LeWM's jepa.py would clash with our jepa package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lewm_jepa = load("lewm_jepa", f"{LEWM}/jepa.py")
lewm_module = load("lewm_module", f"{LEWM}/module.py")

from stable_pretraining.backbone.utils import vit_hf   # noqa: E402

torch.manual_seed(0)
D, ACT = 192, 10
model = lewm_jepa.JEPA(                                # values from config/train/model/lewm.yaml
    encoder=vit_hf(size="tiny", patch_size=14, image_size=224, pretrained=False, use_mask_token=False),
    predictor=lewm_module.ARPredictor(num_frames=3, input_dim=D, hidden_dim=D, output_dim=D, depth=6,
                                      heads=16, mlp_dim=2048, dim_head=64, dropout=0.1),
    action_encoder=lewm_module.Embedder(input_dim=ACT, emb_dim=D),
    projector=lewm_module.MLP(D, 2048, D, norm_fn=partial(torch.nn.BatchNorm1d)),
    pred_proj=lewm_module.MLP(D, 2048, D, norm_fn=partial(torch.nn.BatchNorm1d)),
).eval()

B, S, H, T = 1, 300, 1, 5
frame = torch.rand(B, H, 3, 224, 224)
goal = torch.rand(B, H, 3, 224, 224)
action = torch.zeros(B, H, ACT)
# what the CEM solver hands to get_cost: every tensor expanded to (B, S, ...) as a view
info = {k: v.unsqueeze(1).expand(B, S, *v.shape[1:]) for k, v in
        dict(pixels=frame, goal=goal, action=action).items()}
candidates = torch.randn(B, S, T, ACT)

tr = Trace(files=[f"{LEWM}/jepa.py", f"{LEWM}/module.py"])
with torch.no_grad(), tr:
    cost = model.get_cost(info, candidates)
print("cost", tuple(cost.shape))

os.makedirs("out/trace", exist_ok=True)
views = {
    # jepa.py level: the predictor is a block called from rollout, its transformer folded
    "lewm_get_cost": {"JEPA.rollout", "JEPA.encode", "JEPA.predict", "JEPA.criterion", "ARPredictor.forward"},
    # one level deeper: the transformer and one conditional block opened
    "lewm_get_cost_deep": {"JEPA.rollout", "JEPA.predict", "ARPredictor.forward", "Transformer.forward",
                           "ConditionalBlock.forward"},
}
for name, opened in views.items():
    g = tr.graph(root="JEPA.get_cost", open=opened)
    print(f"\n===== {name} =====\n" + g.text())
    print("wrote", g.render(f"out/trace/{name}"))
    os.system(f"dot -Tpng out/trace/{name}.dot -o out/trace/{name}.png")
