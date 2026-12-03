import time, numpy as np
from model import init_params, forward, ce_loss, backward
from run import load_domain
x = load_domain("/usr/lib/python3.14/asyncio", 800000)
p = init_params(256, 64, 640, seed=1)
n = sum(v.size for v in p.values())
B, T = 64, 64
rng = np.random.default_rng(0)
starts = rng.integers(0, len(x)-T-2, size=B)
xb = np.stack([x[s:s+T] for s in starts]); yb = np.stack([x[s+1:s+T+1] for s in starts])
N = 15
t0 = time.time()
for i in range(N):
    logits, hs, ex = forward(p, xb)
    loss, dl = ce_loss(logits, yb)
    g = backward(p, xb, yb, hs, ex, dl)
dt = (time.time()-t0)/N
spe = int(len(x)*0.9)//B
print(f"params={n} {dt*1000:.1f} ms/step loss={loss:.4f} steps/ep={spe} ep={dt*spe/60:.1f}min")
print(f"20ep*7runs = {dt*spe*20*7*1.15/3600:.1f} h")
