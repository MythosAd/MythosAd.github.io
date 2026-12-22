"""Numbers for the GFPO article. Run: python check.py

Four kinds of answer: short or long, right or wrong. The policy is a softmax over the four.
"""
import json
from itertools import product
from math import comb, sqrt
from pathlib import Path
import numpy as np

SR, SW, LR, LW = range(4)  # short right, short wrong, long right, long wrong
RIGHT = np.array([1, 0, 1, 0.])
LONG = np.array([0, 0, 1, 1.])


def policy(long_share, acc_short, acc_long):
    s = 1 - long_share
    return np.array([s * acc_short, s * (1 - acc_short), long_share * acc_long, long_share * (1 - acc_long)])


def update(counts, keep=None, penalty=0.0, tax=0.0):
    """Sum of advantages per kind of answer. `keep` keeps the shortest; the rest get -penalty. `tax` prices length."""
    counts = np.array(counts, float)
    kept = counts.copy()
    if keep is not None:
        drop = counts.sum() - keep
        for pair in ((LR, LW), (SR, SW)):  # drop long answers first, in proportion within a length class
            m = counts[list(pair)].sum()
            cut = min(drop, m)
            if m:
                for c in pair:
                    kept[c] -= cut * counts[c] / m
            drop -= cut
    r = RIGHT - tax * LONG
    n = kept.sum()
    mean = kept @ r / n
    sd = sqrt(max(kept @ (r - mean) ** 2 / n, 0))
    adv = (r - mean) / sd if sd > 1e-9 else np.zeros(4)
    return kept * adv - penalty * (counts - kept)


def drift_long(p, G, **kw):
    """Expected relative change of the share of long answers per unit of learning rate, exact over all groups."""
    total = np.zeros(4)
    for a, b, c in product(range(G + 1), repeat=3):
        d = G - a - b - c
        if d < 0:
            continue
        pr = comb(G, a) * comb(G - a, b) * comb(G - a - b, c) * p[0] ** a * p[1] ** b * p[2] ** c * p[3] ** d
        if pr > 1e-12:
            u = update((a, b, c, d), **kw)
            total += pr * (u - u.sum() * p) / G
    dp = p * (total - p @ total)
    return (dp @ LONG) / (p @ LONG), total


# By hand: 8 answers, 4 short (3 right, 1 wrong), 4 long.
print('group of 8, keep 4: three short right, one short wrong ->', np.round(update((3, 1, 2, 2), keep=4), 3))
print('group of 8, keep 4: one short right, three short wrong ->', np.round(update((1, 3, 4, 0), keep=4), 3))

grid = [round(x, 2) for x in np.arange(.05, 1, .05)]
data = {'GRPO': [], 'GFPO': [], 'GRPO with a length price': []}
print('\nhalf of all answers are long and 60% of the long ones are right')
print('short accuracy   GRPO    GFPO 8/16   length price 0.3')
for a in grid:
    p = policy(.5, a, .6)
    g = drift_long(p, 16)[0]
    f = drift_long(p, 16, keep=8)[0]
    t = drift_long(p, 16, tax=.3)[0]
    data['GRPO'].append([a, round(g, 4)]); data['GFPO'].append([a, round(f, 4)]); data['GRPO with a length price'].append([a, round(t, 4)])
    if a in (.05, .1, .3, .5, .7, .9, .95):
        print(f'{a:10.2f} {g:+10.3f} {f:+10.3f} {t:+12.3f}')
Path(__file__).with_name('data.json').write_text(json.dumps(data))

print('\nGFPO keeps the logits of long answers fixed when every kept answer is short:')
p = policy(.5, .7, .6)
u = update((6, 2, 5, 3), keep=8)
print('  sums per kind', np.round(u, 3), ' total', round(u.sum(), 12))

# Hard problems: right answers are rare and long. How often does the filter throw away the only right answer?
rng = np.random.default_rng(0)
for share_right_long in (.5, .8, 1.0):
    lost = seen = 0
    for _ in range(200_000 // 10):
        long = rng.random(16) < .5
        right = rng.random(16) < np.where(long, .10 * share_right_long, .10 * (1 - share_right_long))
        if right.any():
            seen += 1
            length = np.where(long, 1, 0) + rng.random(16) * .5
            keep = np.argsort(length)[:8]
            lost += not right[keep].any()
    print(f'  {share_right_long:.0%} of right answers are long: a group with a right answer loses all of them {lost / seen:.0%} of the time')
