"""Small programs behind the eight answers. Run: python check.py"""
from itertools import product
from math import comb
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(0)

# Question 2. Every rule for guessing unseen labels is right half the time, averaged over all worlds.
points, train = 6, 4
worlds = list(product((0, 1), repeat=points))
rules = {'copy the first label': lambda s: [s[0]] * 2, 'majority': lambda s: [int(sum(s) > 2)] * 2, 'always 1': lambda s: [1, 1], 'opposite of the majority': lambda s: [int(sum(s) <= 2)] * 2}
for name, f in rules.items():
    print(f'  {name:26s} accuracy on unseen points, averaged over {len(worlds)} worlds: {np.mean([[g == t for g, t in zip(f(w[:train]), w[train:])] for w in worlds]):.3f}')


# Question 3. Rademacher complexity: how well can the class follow coin flips?
def thresholds(m):  # labelings of m sorted points by "x >= t", both signs
    base = np.array([[1 if i >= t else -1 for i in range(m)] for t in range(m + 1)])
    return np.r_[base, -base]


print('\nbest correlation of threshold rules with random labels')
for m in (10, 40, 160, 640):
    H = thresholds(m)
    print(f'  m = {m:4d}: {np.mean([(H @ rng.choice([-1, 1], m)).max() / m for _ in range(400)]):.3f}', end='')
print('\n  a class that contains every labeling scores 1.000 at every m')


# Question 5. Which labelings of points in the plane can a line produce?
def separable(x, y):
    a = -y[:, None] * np.c_[x, np.ones(len(x))]
    return linprog(np.zeros(3), A_ub=a, b_ub=-np.ones(len(x)), bounds=[(None, None)] * 3, method='highs').status == 0


def count(x):
    return sum(separable(x, np.array(y)) for y in product((-1, 1), repeat=len(x)))


print('\nlabelings of random points in the plane that a line can produce')
for m in range(1, 9):
    lines = count(rng.normal(size=(m, 2)))
    sauer = sum(comb(m, i) for i in range(4))
    print(f'  m = {m}: lines {lines:3d}   formula m^2 - m + 2 = {m * m - m + 2:3d}   Sauer bound for d = 3: {sauer:3d}   all {2 ** m}')
square = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], float)
print('  four corners of a square, opposite corners alike:', separable(square, np.array([1, 1, -1, -1])))

# Question 7. SGD on a noisy bowl, constant against decreasing steps.
for name, step in (('constant 0.1', lambda t: .1), ('1 / (t + 10)', lambda t: 1 / (t + 10))):
    w = np.full(2000, 5.0)
    marks = []
    for t in range(1, 100_001):
        w -= step(t) * (w + rng.normal(size=2000))
        if t in (100, 1000, 10_000, 100_000):
            marks.append(f'{t:,}: {np.sqrt((w ** 2).mean()):.4f}')
    print(f'\ndistance to the minimum, step {name}:  ' + '   '.join(marks), end='')

# Question 8.
print('\n\nSauer bound for d = 3 against all labelings')
for m in (3, 10, 100, 1000):
    print(f'  m = {m}: {sum(comb(m, i) for i in range(4)):,} of {float(2 ** m):.3g}')
