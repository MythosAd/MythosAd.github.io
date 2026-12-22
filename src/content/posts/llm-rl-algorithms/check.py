"""Numbers for the one-gradient article. Run: python check.py"""
import numpy as np

H = lambda p: -(p * np.log(p)).sum()
soft = lambda z: np.exp(z - np.logaddexp.reduce(z))

p = np.array([.7, .2, .1])
print(f'p = {p}, entropy {H(p):.3f} nats, threshold exp(-H) = {np.exp(-H(p)):.3f}')
for i in range(3):
    # one small step that raises the log probability of token i, as in training on it with weight 1
    q = soft(np.log(p) + .1 * (np.eye(3)[i] - p))
    exact = -(p[i] * (np.log(p[i]) + H(p)) - (p ** 2 * (np.log(p) + H(p))).sum())
    print(f'  train on token {i} (p = {p[i]}): entropy change {H(q) - H(p):+.4f}   first order {.1 * exact:+.4f}')

# Raising one logit alone: dH/dz_i = -p_i (log p_i + H).
rng = np.random.default_rng(0)
worst = 0
for _ in range(1000):
    z = rng.normal(size=8) * 2
    i = rng.integers(8)
    h = 1e-5
    num = (H(soft(z + h * np.eye(8)[i])) - H(soft(z - h * np.eye(8)[i]))) / (2 * h)
    q = soft(z)
    worst = max(worst, abs(num + q[i] * (np.log(q[i]) + H(q))))
    assert (num > 0) == (q[i] < np.exp(-H(q)))
print(f'dH/dz_i = -p_i (log p_i + H): largest error {worst:.1e} over 1,000 random distributions, sign rule holds in all')

# Equal weights on the model's own samples cancel on average.
z = rng.normal(size=50)
q = soft(z)
mean_update = (q[:, None] * (np.eye(50) - q)).sum(0)
print(f'equal weight on on-policy samples: mean update {np.abs(mean_update).max():.1e}')

# Pushing one answer down leaves the odds among all the others alone.
i = 3
q2 = soft(z - 2.0 * np.eye(50)[i])
others = np.arange(50) != i
print(f'push answer {i} down: ratio q2/q over the others ranges from {(q2 / q)[others].min():.6f} to {(q2 / q)[others].max():.6f}')

for a in (.5, .1, .01, .001):
    print(f'accuracy {a}: a success carries {-np.log(a):.2f} nats, a failure {-np.log(1 - a):.4f}, ratio {np.log(a) / np.log(1 - a):.0f}')
print(f'perplexity of a coin {np.exp(H(np.array([.5, .5]))):.1f}, of a fair die {np.exp(H(np.ones(6) / 6)):.1f}, of p above {np.exp(H(p)):.2f}')
