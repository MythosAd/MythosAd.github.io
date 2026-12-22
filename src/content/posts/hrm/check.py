"""How good is a one-step gradient? Run: python check.py

z* solves z = tanh(W z + U x). Its exact gradient needs (I - J)^-1; the one-step gradient
replaces that inverse by the identity. Compare the two as the loop contracts less and less.
"""
import json
from pathlib import Path
import numpy as np

n = 64


def trial(gain, rng, more=(1, 2, 4, 8)):
    W = rng.normal(size=(n, n)) / np.sqrt(n)
    W *= gain / np.linalg.norm(W, 2)
    x = rng.normal(size=n) * .5
    z, steps = np.zeros(n), 0
    while True:
        new = np.tanh(W @ z + x)
        steps += 1
        if np.abs(new - z).max() < 1e-12 or steps > 20_000:
            break
        z = new
    D = 1 - np.tanh(W @ z + x) ** 2
    J = D[:, None] * W                      # d f / d z at the fixed point
    c = rng.normal(size=n)                  # d loss / d z
    exact = np.linalg.solve((np.eye(n) - J).T, c)
    out = []
    v, total = c.copy(), np.zeros(n)
    for k in range(1, max(more) + 1):       # c + J^T c + (J^T)^2 c + ...
        total += v
        v = J.T @ v
        if k in more:
            g, h = np.outer(total * D, z), np.outer(exact * D, z)
            out.append((g * h).sum() / np.linalg.norm(g) / np.linalg.norm(h))
    return np.linalg.norm(J, 2), out


rng = np.random.default_rng(0)
rows = []
print('contraction of the loop    cosine between truncated and exact gradient, terms kept: 1, 2, 4, 8')
for gain in (.2, .4, .6, .8, 1.0, 1.2, 1.4):
    r = [trial(gain, rng) for _ in range(200)]
    rho = np.mean([a for a, _ in r])
    cos = np.mean([b for _, b in r], axis=0)
    low = np.quantile([b[0] for _, b in r], .05)
    rows.append((rho, cos))
    print(f'  {rho:.2f}   ', '  '.join(f'{v:.3f}' for v in cos), f'   worst 5% with one term: below {low:.3f}')

L, H, segments, layers = 2 * 2, 2, 16, 4
print(f'\nper segment: {L} low-level calls + {H} high-level calls, {layers} layers each = {(L + H) * layers} layers')
print(f'{segments} segments: {(L + H) * layers * segments} layers of computation from {2 * layers} layers of weights; gradient reaches {2 * layers} of {(L + H) * layers} per segment')
