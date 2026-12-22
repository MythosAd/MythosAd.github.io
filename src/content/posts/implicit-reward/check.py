"""Numbers for the advantage-curve article. Run: python check.py"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binom

rng = np.random.default_rng(0)
sigma = lambda p: np.sqrt(p * (1 - p))

# Strength S(p) = p * A_right = -(1 - p) * A_wrong, and the utility it climbs: U'(p) = S(p) / (p (1 - p)).
rules = {
    'reward minus mean': (lambda p: p * (1 - p), lambda p: p),
    'GRPO': (sigma, lambda p: 2 * np.arcsin(np.sqrt(p))),
    'SFT on right answers': (lambda p: 1 - p, lambda p: np.log(p)),
    'log odds': (lambda p: np.ones_like(p), lambda p: np.log(p / (1 - p))),
}
for k in (2, 4, 8):
    rules[f'Pass@{k}'] = (lambda p, k=k: p * np.sqrt((1 - p) ** k / (1 - (1 - p) ** k)),
                          lambda p, k=k: 2 / k * np.arcsin(np.sqrt(1 - (1 - p) ** k)))

p = np.linspace(.01, .8, 80)
h = 1e-6
for name, (S, U) in rules.items():
    slope = (U(p + h) - U(p - h)) / (2 * h)
    print(f"{name:22s} largest relative gap between U' and S/(p(1-p)): {np.abs(slope / (S(p) / (p * (1 - p))) - 1).max():.1e}")

# A policy that is not a table: 60 answers whose logits are a random two-layer function of 40 parameters.
A, B = rng.normal(size=(60, 30)), rng.normal(size=(30, 40)) / 6
right = rng.random(60) < .25


def policy(theta):
    z = A @ np.tanh(B @ theta)
    q = np.exp(z - z.max())
    return q / q.sum()


def grad_logp(theta):  # d log pi(o) / d theta, one row per answer
    q = policy(theta)
    J = A @ np.diag(1 - np.tanh(B @ theta) ** 2) @ B
    return J - q @ J


theta = rng.normal(size=40)
q, G = policy(theta), grad_logp(theta)
acc = q[right].sum()
print(f'\npolicy with accuracy {acc:.3f}: mean update against the gradient of U, by finite differences')
for name, (S, U) in rules.items():
    a = np.where(right, S(acc) / acc, -S(acc) / (1 - acc))
    update = (q * a) @ G
    num = np.array([(U(policy(theta + h * e)[right].sum()) - U(policy(theta - h * e)[right].sum())) / (2 * h) for e in np.eye(40)])
    print(f'{name:22s} relative error {np.linalg.norm(update - num) / np.linalg.norm(num):.1e}')

# What a group of N answers can deliver: average S over the number right that actually shows up.
N = 32
c = np.arange(N + 1)


def seen(S, p):
    s = np.where((c == 0) | (c == N), 0, S(np.clip(c / N, 1e-12, 1 - 1e-12)))
    return (binom.pmf(c[:, None], N, np.atleast_1d(p)) * s[:, None]).sum(0)


tiny = 1e-6
for name in ('reward minus mean', 'GRPO', 'Pass@4', 'SFT on right answers'):
    print(f"{name:22s} value of the first point of accuracy, N = 32: {seen(rules[name][0], tiny)[0] / tiny:.2f}")

grid = np.r_[np.linspace(.002, .1, 50), np.linspace(.11, .99, 89)]
Path(__file__).with_name('data.json').write_text(json.dumps(
    {name: [[round(float(x), 4), round(float(v), 4)] for x, v in zip(grid, rules[name][0](grid) / (grid * (1 - grid)))]
     for name in ('reward minus mean', 'GRPO', 'Pass@4', 'SFT on right answers')}))
for x in (.01, .05, .5, .9):
    print(f'p = {x:.2f}', {name: round(float(rules[name][0](np.array(x)) / (x * (1 - x))), 2) for name in rules})
