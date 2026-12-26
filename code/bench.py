"""Time a single batch of forward/backward work, without updating the weights."""
import argparse
from pathlib import Path
import sysconfig
import time

import numpy as np

from model import init_params, forward, ce_loss, backward
from run import T_DOM, _batch, load_domain, steps_per_epoch, validation_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(sysconfig.get_path("stdlib")) / "asyncio")
    parser.add_argument("--bytes", type=int, default=800_000)
    parser.add_argument("--hidden", type=int, default=640)
    parser.add_argument("--iterations", type=int, default=15)
    args = parser.parse_args()
    if min(args.bytes, args.hidden, args.iterations) <= 0:
        parser.error("参数必须为正整数")
    data = load_domain(args.root, args.bytes)
    train = data[:-validation_bytes(len(data))]
    if len(train) <= T_DOM:
        parser.error(f"{args.root} 中的 Python 源码不足")
    params = init_params(256, 64, args.hidden, seed=1)
    batch_size = 64
    x, y = _batch(train, batch_size, T_DOM, np.random.default_rng(0))
    start = time.perf_counter()
    for _ in range(args.iterations):
        logits, hs, ex = forward(params, x)
        loss, dl = ce_loss(logits, y)
        backward(params, x, y, hs, ex, dl)
    seconds = (time.perf_counter() - start) / args.iterations
    steps = steps_per_epoch(len(train), batch_size)
    print(f"params={sum(v.size for v in params.values())} train_bytes={len(train)} "
          f"{seconds * 1000:.1f} ms/step loss={loss:.4f} steps/ep={steps} "
          f"forward+backward={seconds * steps:.2f}s/ep")


if __name__ == "__main__":
    main()
