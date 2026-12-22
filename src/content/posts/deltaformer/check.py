"""Numbers for the DeltaFormer article. Run: python check.py"""
import random
import numpy as np

rng = np.random.default_rng(0)

# A memory written three times: A = 1, B = 2, A = 3.
keys = {'A': np.array([1., 0]), 'B': np.array([0, 1.])}
log = [('A', 1.), ('B', 2.), ('A', 3.)]
K = np.array([keys[k] for k, _ in log]); V = np.array([v for _, v in log])
sharp = 50.0
attend = lambda q: (lambda w: w @ V / w.sum())(np.exp(sharp * K @ q))
S = np.zeros(2)
for k, v in log:
    S += (v - S @ keys[k]) * keys[k]
print(f"attention reads A = {attend(keys['A']):.2f}, B = {attend(keys['B']):.2f};  delta rule reads A = {S @ keys['A']:.2f}, B = {S @ keys['B']:.2f}")

# Any kernel: write what is new, u_t = v_t - sum_{i<t} k(k_i, k_t) u_i. That is a triangular system.
T, d = 512, 16
K = rng.normal(size=(T, d)); K /= np.linalg.norm(K, axis=1, keepdims=True)
V = rng.normal(size=(T, 8))
G = np.exp(8 * (K @ K.T - 1))                 # kernel with k(x, x) = 1
L = np.tril(G, -1)


def step_by_step():
    U = np.zeros_like(V)
    for t in range(T):
        U[t] = V[t] - L[t, :t] @ U[:t]
    return U


def in_blocks(B):
    U = np.zeros_like(V)
    for a in range(0, T, B):
        b = min(a + B, T)
        rest = V[a:b] - L[a:b, :a] @ U[:a]                          # one matrix product, like attention
        U[a:b] = np.linalg.solve(np.eye(b - a) + L[a:b, a:b], rest)  # a small triangular solve
    return U


U = step_by_step()
print('one solve against the loop:', f'{np.abs(np.linalg.solve(np.eye(T) + L, V) - U).max():.1e}')
for B in (16, 64, 256):
    print(f'  blocks of {B:3d}: {T // B:3d} sequential rounds, largest difference {np.abs(in_blocks(B) - U).max():.1e}')

# The shell game. Erasing along e_i - e_j exchanges what is stored under i and j.
n = 5
S = np.eye(n)
cups = list(range(n))
random.seed(1)
for _ in range(100_000):
    i, j = random.sample(range(n), 2)
    k = np.zeros(n); k[i], k[j] = 1, -1
    S = S - np.outer(S @ k, k)
    cups[i], cups[j] = cups[j], cups[i]
print('after 100,000 swaps the memory says', [int(S[:, c].argmax()) for c in range(n)], 'and the cups say', cups, ' drift', f'{np.abs(S - np.eye(n)[:, cups]).max():.1e}')

# Rewriting one key again and again: the error is multiplied by 1 - k(x, x) each time.
print('\nself-similarity c = k(x, x), error after 1, 2, 10, 50 rewrites of the same key')
for c in (.5, 1.0, 1.5, 2.0, 2.1):
    e, seen = 1.0, []
    for t in range(1, 51):
        e *= 1 - c
        if t in (1, 2, 10, 50):
            seen.append(f'{e:+.3g}')
    print(f'  c = {c}: ', '  '.join(seen))

# The same instability inside the triangular solve.
print('\nlargest entry of U for unit values, 512 writes to 16 repeated keys')
base = rng.normal(size=(16, d)); base /= np.linalg.norm(base, axis=1, keepdims=True)
K = base[rng.integers(16, size=T)]
G = np.exp(8 * (K @ K.T - 1))
for c in (1.0, 1.9, 2.1, 2.5):
    U = np.linalg.solve(np.eye(T) + np.tril(c * G, -1), np.ones((T, 1)))
    print(f'  c = {c}: {np.abs(U).max():.3g}')
