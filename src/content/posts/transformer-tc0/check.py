"""Circuits for the one-forward-pass article. Run: python check.py"""
from functools import reduce
from itertools import permutations, product
import random


def gate(xs, ws, threshold):
    """One threshold gate: fires when the weighted sum of its inputs reaches the threshold."""
    return int(sum(x * w for x, w in zip(xs, ws)) >= threshold)


def parity(bits):
    n = len(bits)
    at_least = [gate(bits, [1] * n, j) for j in range(1, n + 1)]     # layer 1: is the count >= j?
    signs = [1 if j % 2 else -1 for j in range(1, n + 1)]
    return gate(at_least, signs, 1)                                  # layer 2: +1 -1 +1 ... leaves 1 or 0


assert all(parity(b) == sum(b) % 2 for n in range(1, 13) for b in product((0, 1), repeat=n))
print('two layers of threshold gates compute parity for every input up to 12 bits, with n + 1 gates')


def mod(bits, m, r):
    """The same trick for any modulus: is the count of ones congruent to r mod m?"""
    n = len(bits)
    at_least = [1] + [gate(bits, [1] * n, j) for j in range(1, n + 1)]
    inside = [1 if j % m == r else 0 for j in range(n + 1)]
    ws = [inside[j] - (inside[j - 1] if j else 0) for j in range(n + 1)]
    return gate(at_least, ws, 1)


assert all(mod(b, 3, r) == (sum(b) % 3 == r) for n in range(1, 10) for b in product((0, 1), repeat=n) for r in range(3))
print('and counts mod 3 in the same two layers')

compose = lambda p, q: tuple(q[i] for i in p)  # first p, then q
swap_01, cycle = (1, 0, 2, 3, 4), (1, 2, 3, 4, 0)
print('order matters: swap then cycle', compose(swap_01, cycle), ' cycle then swap', compose(cycle, swap_01))


def tree(ps):
    """Combine neighbours in rounds. Associativity makes the grouping free; the order stays."""
    rounds = 0
    while len(ps) > 1:
        ps = [compose(ps[i], ps[i + 1]) if i + 1 < len(ps) else ps[i] for i in range(0, len(ps), 2)]
        rounds += 1
    return ps[0], rounds


random.seed(0)
S5 = list(permutations(range(5)))
for n in (10, 100, 1000, 100_000):
    ps = [random.choice(S5) for _ in range(n)]
    left = reduce(compose, ps)
    t, rounds = tree(ps)
    assert left == t
    print(f'{n:7,d} permutations: left to right {n - 1:7,d} steps in a row, as a tree {rounds:2d} rounds')
print('distinct results a running state must tell apart:', len(S5))
