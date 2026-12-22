"""What three ways of keeping context cost. Run: python check.py

A job needs n primitive steps. Each step adds s tokens of thought and observation. Every model
call reads the instructions (p tokens) and whatever the frame has accumulated.
"""
import json
from pathlib import Path
import random

p, s, m, z = 2000, 1000, 200, 4000  # instructions, tokens per step, tokens per returned value, size of a rolling summary


def flat(n):
    read = peak = 0
    context = p
    for _ in range(n):
        context += s
        read += context
        peak = max(peak, context)
    return read, peak


def rolling(n):
    """One frame, but the history is rewritten into z tokens after every step."""
    return n * (p + z + s), p + z + s


def calls(n, b):
    """Frames of at most b steps. A frame that needs more delegates, and each call returns m tokens."""
    read = peak = 0

    def frame(k):
        nonlocal read, peak
        context = p
        if k <= b:
            for _ in range(k):
                context += s
                read += context
        else:
            parts = [k // b + (i < k % b) for i in range(b)]
            for part in parts:
                frame(part)
                context += m
                read += context
        peak = max(peak, context)

    frame(n)
    return read, peak


def depth(n, b):
    return 0 if n <= b else 1 + depth(-(-n // b), b)


b = 16
print(f'instructions {p}, step {s}, return value {m}, rolling summary {z}, at most {b} steps per frame')
print('steps    one growing context          rolling summary        calls and returns')
data = {'one growing context': [], 'rolling summary': [], 'calls and returns': []}
for n in (16, 64, 256, 1024, 4096):
    f, r, c = flat(n), rolling(n), calls(n, b)
    print(f'{n:5d}   {f[0]:>14,d} read {f[1]:>10,d} peak   {r[0]:>11,d} {r[1]:>6,d}   {c[0]:>11,d} {c[1]:>7,d}')
    if n in (b, b ** 2, b ** 3):                      # the figure: full trees only
        for name, v in zip(data, (f, r, c)):
            data[name].append([n, v[0]])
    assert f[0] == n * p + s * n * (n + 1) // 2
Path(__file__).with_name('data.json').write_text(json.dumps(data))

# Providers charge less for a prefix they have just read. What if those tokens cost a tenth?
def cached(n, discount=.1):
    """Price in full-price tokens for the three designs. A frame's prefix is unchanged from one call to the next."""
    def frame(k, piece):
        context = p
        first = context + piece                       # the first call reads everything at full price
        return first + sum(discount * (context + t * piece) + piece for t in range(1, k))

    def tree(k):
        if k <= b:
            return frame(k, s)
        return frame(b, m) + sum(tree(k // b + (i < k % b)) for i in range(b))

    rolling_price = (p + z + s) + (n - 1) * (discount * p + z + s)  # only the instructions stay the same
    return frame(n, s), rolling_price, tree(n)


print('\nwith cached tokens at a tenth of the price, in full-price tokens')
for n in (64, 256, 1024):
    print(f'  n = {n:5d}: ' + ', '.join(f'{name} {v:,.0f}' for name, v in zip(data, cached(n))))

print('\nhow often is a fact rewritten before the final answer reads it, and does it survive if each rewrite loses 1%?')
for n in (64, 256, 1024):
    k = depth(n, b) + 1
    first = .99 ** (n - 1)
    mean = sum(.99 ** (n - t) for t in range(1, n + 1)) / n
    print(f'  n = {n:5d}: rolling summary {n - 1} times for the first step, survives {first:.1%} (average over steps {mean:.0%});  calls {k} times, survives {.99 ** k:.1%}')

random.seed(0)
n, trials = 256, 4000
alive = sum(all(random.random() < .99 for _ in range(n - 1)) for _ in range(trials)) / trials
print(f'  simulated, first of {n} steps under a rolling summary: {alive:.1%}')

# Errors: sixteen calls that must all be right, with and without a check at each return.
ok = .95
caught = .9
checked = ok + (1 - ok) * caught * ok                 # an error that is caught gets one more try
print(f'\nsixteen calls, each right {ok:.0%} of the time: all right {ok ** 16:.0%}; with a check that catches {caught:.0%} of errors and one retry {checked ** 16:.0%}')
