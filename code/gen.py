"""从训好的参数采样一段，看模型到底学到了什么结构。

用法: python3 gen.py <params.npz> "<seed文本>" [字节数] [温度]
"""
import sys
import numpy as np

from model import forward


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def main():
    path = sys.argv[1]
    seed = sys.argv[2].encode()
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    temp = float(sys.argv[4]) if len(sys.argv) > 4 else 0.7

    with np.load(path) as z:
        p = {k: z[k] for k in z.files}

    # 先把 seed 喂进去，拿最后一个隐状态
    xs = np.array([[b] for b in seed], dtype=np.int64).T  # (1, len)
    logits, hs, _ = forward(p, xs)
    h = hs[:, -1, :]
    last = logits[0, -1]

    rng = np.random.default_rng(7)
    out = bytearray()
    for _ in range(n):
        prob = softmax(last / temp)
        nxt = int(rng.choice(len(prob), p=prob))
        out.append(nxt)
        logits, hs, _ = forward(p, np.array([[nxt]], dtype=np.int64), h)
        h = hs[:, -1, :]
        last = logits[0, -1]

    sys.stdout.buffer.write(seed + out)


if __name__ == "__main__":
    main()
