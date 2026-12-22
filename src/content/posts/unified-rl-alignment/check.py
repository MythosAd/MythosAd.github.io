"""Numbers for the ratio article. Run: python check.py

Twelve small problems: 3 tokens, 9 steps, 19,683 sequences each, so every mean and variance
is an exact sum over all sequences. The tables report the median over the twelve.
"""
import json
from itertools import product
from pathlib import Path
import numpy as np

V, T = 3, 9
seqs = np.array(list(product(range(V), repeat=T)))
prev = np.c_[np.full(len(seqs), V), seqs[:, :-1]]  # previous token, or a start symbol
row, col = np.indices(seqs.shape)
REWARDS = [
    np.array([any((s[i:i + 3] == [0, 1, 2]).all() for i in range(T - 2)) for s in seqs]),  # contains 0 1 2
    (seqs.sum(1) % 3 == 0) & (seqs[:, -1] == 1),                                          # sum divisible by 3, ends in 1
    (seqs == 0).sum(1) >= 5,                                                              # at least five zeros
]


def logp(theta):
    z = theta - np.logaddexp.reduce(theta, axis=1, keepdims=True)
    return z[prev, seqs]


def scores(theta):
    """d log pi(token) / d theta for every sequence and step."""
    pi = np.exp(theta - np.logaddexp.reduce(theta, axis=1, keepdims=True))
    out = np.zeros((len(seqs), T, V + 1, V))
    out[row, col, prev] -= pi[prev]
    out[row, col, prev, seqs] += 1
    return out.reshape(len(seqs), T, -1)


def weights(r, a, eps=.2, cap=1.5):
    """The factor each method puts on advantage * grad log pi(token)."""
    W = r.prod(1, keepdims=True)
    spent = ((r > 1 + eps) & (a > 0)) | ((r < 1 - eps) & (a < 0))
    return {
        'whole-sequence ratio': np.broadcast_to(W, r.shape),
        'no ratio': np.ones_like(r),
        'token ratio': r,
        'token ratio, clipped': np.where(spent, 0, r),
        'token ratio, capped': np.minimum(r, cap),
        'geometric mean': np.broadcast_to(W ** (1 / T), r.shape),
    }


drifts = (0, .02, .05, .1, .2, .3, .5, .7, 1.0)
found = {}
for seed in range(12):
    rng = np.random.default_rng(seed)
    reward = REWARDS[seed % 3].astype(float)
    old = rng.normal(size=(V + 1, V)) * .5
    lp0 = logp(old)
    P0 = np.exp(lp0.sum(1))
    adv = reward - P0 @ reward
    # Drift by following the exact gradient, as repeated steps on one batch would.
    theta, path = old.copy(), []
    while True:
        lp = logp(theta)
        path.append((P0 @ (lp0 - lp).sum(1), theta.copy()))
        if path[-1][0] > 1.05 or len(path) > 6000:
            break
        theta = theta + .1 * ((np.exp(lp.sum(1)) * adv) @ scores(theta).sum(1)).reshape(theta.shape)
    for d in drifts:
        kl, th = min(path, key=lambda x: abs(x[0] - d))
        if abs(kl - d) > .1 * d + 1e-9:
            continue
        lp, S = logp(th), scores(th)
        g = (np.exp(lp.sum(1)) * adv) @ S.sum(1)
        r = np.exp(lp - lp0)
        for name, w in weights(r, adv[:, None]).items():
            one = adv[:, None] * np.einsum('st,stk->sk', w, S)
            mean = P0 @ one
            size = np.linalg.norm(g)
            bias = np.linalg.norm(mean - g) / size
            sd = np.sqrt(P0 @ ((one - mean) ** 2).sum(1)) / size
            cos = mean @ g / np.linalg.norm(mean) / size
            found.setdefault((name, d), []).append((bias, sd, cos, np.sqrt(bias ** 2 + sd ** 2 / 64)))

for d in (0, .02, .1, .3, 1.0):
    print(f'\ndrift of {d} nats per sequence, median of {len(found["no ratio", d])} problems')
    for name in weights(np.ones((1, T)), np.ones((1, 1))):
        v = np.array(found[name, d])
        m = np.median(v, axis=0)
        print(f'  {name:22s} bias {m[0]:6.1%}  sd of one sample {m[1]:5.1f}  direction {m[2]:6.3f} [{v[:, 2].min():6.3f}, {v[:, 2].max():6.3f}]  error with 64 samples {m[3]:6.1%}')

names = ('whole-sequence ratio', 'no ratio', 'token ratio', 'token ratio, clipped')
data = {n: [[d, round(float(np.median([x[3] for x in found[n, d]])), 4)] for d in drifts] for n in names}
Path(__file__).with_name('data.json').write_text(json.dumps(data))

rng = np.random.default_rng(0)
print('\nshare of samples that still count, exp(-T s^2); s is the sd of one token\'s log ratio')
for s, n in ((.02, 1000), (.02, 4000), (.05, 1000), (.05, 4000)):
    w = np.exp(rng.normal(-n * s * s / 2, s * np.sqrt(n), 1_000_000))
    print(f'  s = {s:.2f}, T = {n}: {np.exp(-n * s * s):8.3%}  simulated {w.sum() ** 2 / (w ** 2).sum() / len(w):8.3%}   sd of the mean log ratio {s / np.sqrt(n):.1e}')
print('\n1.01 per token for 1,000 tokens multiplies to', f'{1.01 ** 1000:,.0f}')

# A saturating weight on positive advantages: four right answers among ten, stateless policy.
def bandit(saturate, seed, steps=6000, n=8, lr=.25):
    rng = np.random.default_rng(seed)
    z = np.zeros(10)
    good = np.arange(10) < 4
    for _ in range(steps):
        p = np.exp(z - z.max()); p /= p.sum()
        o = rng.choice(10, n, p=p)
        a = good[o] - good[o].mean()
        s = np.where(a > 0, 1 / (1 + np.exp(20 * (p[o] - .5))), 1) if saturate else np.ones(n)
        g = np.zeros(10)
        np.add.at(g, o, a * s)
        z += lr * (g - (a * s).sum() * p) / n
        z -= z.mean()
    p = np.exp(z - z.max()); p /= p.sum()
    q = p[good] / p[good].sum()
    return p[good].sum(), np.exp(-(q * np.log(q)).sum())


for name, flag in (('plain weight', False), ('saturating weight', True)):
    v = np.array([bandit(flag, s) for s in range(60)])
    print(f'{name:18s} accuracy {v[:, 0].mean():.3f}   right answers in use (of 4), mean {v[:, 1].mean():.2f}, lowest {v[:, 1].min():.2f}')
