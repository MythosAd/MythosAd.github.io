"""Width scaling measured on a small network. Run: python check.py [sweep]

A ReLU network with 64 inputs, two width-by-width hidden matrices and 10 outputs, in plain numpy.
Without arguments: how far one step moves each layer's output, for three optimizers.
With "sweep": the best Adam learning rate at five widths, with and without muP scaling.
"""
import json
import sys
from pathlib import Path
import numpy as np

D_IN, D_OUT, BASE = 64, 10, 64
f32 = np.float32


def data(seed=0, n=2048):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(D_IN, n)).astype(f32)
    a, b = rng.normal(size=(32, D_IN)) / 8, rng.normal(size=(D_OUT, 32)) / np.sqrt(32)
    y = (b @ np.tanh(2 * a @ x)).astype(f32)
    return x, y / y.std()


def init(d, seed, mup=True):
    rng = np.random.default_rng(seed)
    out_var = BASE / d ** 2 if mup else 1 / d
    return [(rng.normal(size=s) * np.sqrt(v)).astype(f32) for s, v in
            (((d, D_IN), 1 / D_IN), ((d, d), 2 / d), ((d, d), 2 / d), ((D_OUT, d), out_var))]


def forward(W, x):
    h = [x]
    for w in W[:-1]:
        z = w @ h[-1]
        h.append(np.maximum(z, 0))
    return h, W[-1] @ h[-1]


def factors(W, x, y):
    """Each gradient as a product left @ right.T, with one column per example."""
    h, out = forward(W, x)
    back = (out - y) / x.shape[1]
    left = [back]
    for i in range(len(W) - 2, -1, -1):
        back = (W[i + 1].T @ back) * (h[i + 1] > 0)
        left.insert(0, back)
    return left, h, float(((out - y) ** 2).mean())


def grads(W, x, y):
    left, h, loss = factors(W, x, y)
    return [a @ b.T for a, b in zip(left, h)], loss


def orthogonalized(left, right):
    """The Muon update: every nonzero singular value of the gradient set to one."""
    qa, ra = np.linalg.qr(left)
    qb, rb = np.linalg.qr(right)
    u, s, v = np.linalg.svd(ra @ rb.T)
    keep = s > s[0] * 1e-4
    return qa @ u[:, keep], qb @ v[keep].T


def move(name, left, right):
    """What one step changes in the layer's output, for the examples that produced the step."""
    if name == 'SGD':
        return left @ (right.T @ right)
    if name == 'Adam':
        return np.sign(left @ right.T) @ right
    a, b = orthogonalized(left, right)
    return a @ (b.T @ right)


TABLE = {'SGD': (1, 0, -1), 'Adam': (0, -1, -1), 'Muon': (.5, 0, -.5)}  # exponent of the learning rate in the width


def movement():
    x, y = data()
    x, y = x[:, :8], y[:, :8]
    widths = (256, 512, 1024, 2048, 4096)
    print('how far one step moves a layer\'s output, as a power of the width: muP initialization, the same learning rate everywhere')
    print('optimizer   input layer        hidden layer       output layer      (in brackets: predicted)')
    size = {(n, k): [] for n in TABLE for k in (0, 2, 3)}
    for d in widths:
        acc = {key: [] for key in size}
        for seed in range(6 if d < 2048 else 4):
            left, h, _ = factors(init(d, seed), x, y)
            for n, k in size:
                acc[n, k].append(np.sqrt((move(n, left[k], h[k]) ** 2).mean()))
        for key in size:
            size[key].append(np.mean(acc[key]))
    for n in TABLE:
        slope = [np.polyfit(np.log(widths), np.log(size[n, k]), 1)[0] for k in (0, 2, 3)]
        print(f'{n:9s}', '   '.join(f'{s:+.2f} ({-t:+.1f})' for s, t in zip(slope, TABLE[n])))


def train(d, lr, mup, seed, steps=300, batch=64):
    x, y = data()
    W = init(d, seed, mup)
    m = d / BASE
    lrs = [lr, lr / m, lr / m, lr / m] if mup else [lr] * 4
    M, V = [np.zeros_like(w) for w in W], [np.zeros_like(w) for w in W]
    rng = np.random.default_rng(100 + seed)
    for t in range(1, steps + 1):
        i = rng.integers(x.shape[1], size=batch)
        g, loss = grads(W, x[:, i], y[:, i])
        if not np.isfinite(loss) or loss > 1e4:
            return float('nan')
        for w, gi, mi, vi, l in zip(W, g, M, V, lrs):
            mi *= .9; mi += .1 * gi
            vi *= .999; vi += .001 * gi * gi
            w -= (l / (1 - .9 ** t)) * mi / (np.sqrt(vi / (1 - .999 ** t)) + 1e-8)
    return float(((forward(W, x)[1] - y) ** 2).mean())


def sweep():
    widths = (64, 128, 256, 512, 1024)
    lrs = [2.0 ** e for e in np.arange(-14, -3.9, 1)]
    out = {}
    for mup in (False, True):
        name = 'muP' if mup else 'standard'
        print(f'\n{name}: training loss after 300 steps of Adam')
        print('  width  ' + ' '.join(f'2^{int(np.log2(l)):4d}' for l in lrs) + '   best')
        for d in widths:
            loss = [np.mean([train(d, l, mup, s) for s in range(3 if d < 1024 else 2)]) for l in lrs]
            best = int(np.nanargmin(loss))
            out.setdefault(name, {})[str(d)] = [[int(np.log2(l)), None if np.isnan(v) else round(float(v), 4)] for l, v in zip(lrs, loss)]
            print(f'  {d:5d}  ' + ' '.join(f'{v:6.3f}' if v < 100 else '   big' if v == v else '   nan' for v in loss) + f'   2^{int(np.log2(lrs[best]))}', flush=True)
    Path(__file__).with_name('data.json').write_text(json.dumps(out))


# ReLU halves the second moment, not the variance.
z = np.random.default_rng(0).normal(size=5_000_000)
r = np.maximum(z, 0)
print(f'z standard normal: E[relu(z)^2] = {(r ** 2).mean():.3f}, Var[relu(z)] = {r.var():.3f} (1/2 - 1/(2 pi) = {.5 - 1 / (2 * np.pi):.3f})')
rng = np.random.default_rng(1)
for n in (64, 1024, 16_384):
    x = rng.normal(size=(2000, n))
    print(f'n = {n:6d}: random weights give a sum of size {np.sqrt(((rng.normal(size=(2000, n)) * x).sum(1) ** 2).mean()):9.1f} = sqrt(n) x {np.sqrt(((rng.normal(size=(2000, n)) * x).sum(1) ** 2).mean()) / np.sqrt(n):.2f},  aligned weights {np.abs(x).sum(1).mean():9.1f} = n x {np.abs(x).mean():.2f}') if n < 5000 else None
(sweep if 'sweep' in sys.argv else movement)()
