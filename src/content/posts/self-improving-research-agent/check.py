"""How much does an agent improve a model by trying changes that do nothing? Run: python check.py"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(0)
acc = .60
RUNS = 200_000


def best_of(tries, n):
    """Measured gain of the best of `tries` useless changes, each scored on n fresh questions against a known 60%."""
    return rng.binomial(n, acc, size=(RUNS, tries)).max(1) / n - acc


print('model at 60%, every change is worthless, keep the best score')
data = {}
for n in (500, 2000, 10_000):
    se = np.sqrt(acc * (1 - acc) / n)
    row = []
    for tries in (1, 5, 10, 20, 50, 100):
        g = best_of(tries, n) if tries * RUNS <= 4_000_000 else rng.binomial(n, acc, size=(20_000, tries)).max(1) / n - acc
        row.append([tries, round(100 * g.mean(), 3)])
        if tries in (20, 100) and n == 500:
            print(f'  {n} questions, {tries} tries: standard error {100 * se:.2f} points, best looks {100 * g.mean():+.1f} points, at least +3 in {np.mean(g >= .03):.0%} of the runs')
    data[str(n)] = row
    print(f'  {n:6d} questions:', '  '.join(f'{t} tries {v:+.1f}' for t, v in row))
Path(__file__).with_name('data.json').write_text(json.dumps(data))

# An agent that keeps every apparent winner and measures the next change against it, 20 changes in a row.
n, steps = 500, 20
claimed, true = np.zeros(20_000), np.zeros(20_000)
true += acc
record = np.full(20_000, acc)
for _ in range(steps):
    s = rng.binomial(n, acc, size=20_000) / n
    record = np.maximum(record, s)
print(f'\n{steps} worthless changes in sequence, keep whatever beats the record: claimed {100 * (record - acc).mean():+.1f} points, true 0.0')

# Real changes exist too: one in ten is worth two points, the rest nothing.
good = rng.random((RUNS // 10, 20)) < .1
true_gain = good * .02
score = rng.binomial(500, acc + true_gain) / 500
pick = score.argmax(1)
r = np.arange(len(pick))
print(f'one change in ten is worth 2 points: the winner looks {100 * (score[r, pick] - acc).mean():+.1f}, is worth {100 * true_gain[r, pick].mean():+.2f}; a real one wins {good[r, pick].mean():.0%} of the time')
again = rng.binomial(10_000, acc + true_gain[r, pick]) / 10_000 - acc
keep = again > .01
print(f'  re-test the winner on 10,000 fresh questions and require +1: accepted {keep.mean():.0%}, of those really good {good[r, pick][keep].mean():.0%}')

print('\nquestions needed to see a gain with 80% power at the 5% level, two independent runs')
for gain in (.05, .02, .01):
    p1, p2 = acc, acc + gain
    z = norm.ppf(.975) + norm.ppf(.8)
    print(f'  {100 * gain:.0f} points: {int(np.ceil(z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / gain ** 2)):,} per run')
