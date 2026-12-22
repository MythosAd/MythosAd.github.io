"""Numbers for the Pass@k article. Run: python check.py"""
from itertools import combinations
from math import comb, sqrt
import random


def by_enumeration(right, k):
    """Average the standardized reward of every group of k that contains each answer."""
    n = len(right)
    groups = list(combinations(range(n), k))
    reward = {g: any(right[i] for i in g) for g in groups}
    mean = sum(reward.values()) / len(groups)
    sd = sqrt(mean * (1 - mean))
    if sd == 0:
        return [0.0] * n
    return [sum((reward[g] - mean) / sd for g in groups if i in g) / comb(n - 1, k - 1) for i in range(n)]


def closed_form(n, c, k):
    """What a right and a wrong answer receive when c of n are right."""
    w = n - c
    q = comb(w, k) / comb(n, k)  # chance that a group holds no right answer
    if q in (0, 1):
        return 0.0, 0.0
    a = sqrt(q / (1 - q))
    return a, -a * c / w


print('four answers, one right, k = 2:', [round(a, 4) for a in by_enumeration([1, 0, 0, 0], 2)], closed_form(4, 1, 2))

worst = 0
for n in range(2, 10):
    for c in range(1, n):
        for k in range(1, n + 1):
            a = by_enumeration([1] * c + [0] * (n - c), k)
            r, w = closed_form(n, c, k)
            worst = max(worst, abs(a[0] - r), abs(a[-1] - w), abs(sum(a)))
print('largest gap between enumeration and closed form, n < 10:', f'{worst:.1e}')

print('\nN = 32        right answer         wrong answer      total push')
for c in (1, 4, 16, 28, 29, 31):
    row = [closed_form(32, c, k) for k in (1, 4)]
    push = [c * r - (32 - c) * w for r, w in row]
    print(f'{c:2d} right   k=1 {row[0][0]:6.3f}  k=4 {row[1][0]:6.3f}   k=1 {row[0][1]:7.3f}  k=4 {row[1][1]:7.3f}   k=1 {push[0]:5.1f}  k=4 {push[1]:6.2f}')

best = {k: max(range(1, 32), key=lambda c: c * closed_form(32, c, k)[0]) for k in (1, 2, 4, 8)}
print('number right at which the total push peaks:', best)

# Sampling groups instead of counting them: spread of the estimate for one wrong answer.
random.seed(0)
n, c, k = 32, 4, 4
truth = closed_form(n, c, k)
for m in (32, 128, 512, 2048):
    errs = []
    for _ in range(600):
        gs = [random.sample(range(n), k) for _ in range(m)]
        rs = [any(i < c for i in g) for g in gs]
        mean = sum(rs) / m
        sd = sqrt(mean * (1 - mean)) or 1
        mine = [(r - mean) / sd for g, r in zip(gs, rs) if n - 1 in g]
        if mine:
            errs.append(sum(mine) / len(mine) - truth[1])
    print(f'{m:5d} sampled groups: wrong answer should get {truth[1]:.3f}, typical error {sqrt(sum(e * e for e in errs) / len(errs)):.3f}')
