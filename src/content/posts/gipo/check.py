"""Notes about a question, scored by the information bottleneck and by an entropy bonus. Run: python check.py"""
from itertools import product
from math import log2
import numpy as np

# 1. The toy. A question has six bits; the answer is whether the first two differ. Everything is counted exactly, in bits.
QUESTIONS = list(product((0, 1), repeat=6))
answer = lambda q: q[0] ^ q[1]
NOTES = {  # what is written, and how many coin tosses are added
    'empty': (lambda q: (), 0),
    'the whole question': (lambda q: q, 0),
    'the two bits that matter': (lambda q: q[:2], 0),
    'whether they differ': (answer, 0),
    'whether they differ + 40 tosses': (answer, 40),
}


def entropy(items):
    counts = {}
    for x in items:
        counts[x] = counts.get(x, 0) + 1
    return sum(c / len(items) * log2(len(items) / c) for c in counts.values())


beta = 5
print(f'{"note":33s} about q  about a  random   bottleneck  entropy bonus   (bits, beta = {beta})')
for name, (write, tosses) in NOTES.items():
    about_q = entropy([write(q) for q in QUESTIONS])                 # the note is a function of q, so I(q;r) = H(note)
    about_a = about_q + 1 - entropy([(write(q), answer(q)) for q in QUESTIONS])
    print(f'{name:33s} {about_q:6.0f} {about_a:8.0f} {tosses:8d} {beta * about_a - about_q:11.0f} {beta * about_a + tosses:12.0f}')

# 2. The two bounds, on random tables: 6 questions, 8 notes, 3 answers.
rng = np.random.default_rng(0)
soft = lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)
kl = lambda p, q: (p * np.log(p / q)).sum(-1)
gap_q, gap_a = [], []
for _ in range(1000):
    logits = 2 * rng.normal(size=(6, 8))
    pi, m, reader, truth = soft(logits), soft(rng.normal(size=8)), soft(rng.normal(size=(8, 3))), soft(3 * rng.normal(size=(6, 3)))
    p = pi.mean(0)
    info_q = kl(pi, p).mean()
    price = (pi * np.log(pi / m)).sum(1).mean()
    assert abs(price - info_q - kl(p, m)) < 1e-12                    # price = I(q;r) + KL(p || m)
    joint = np.einsum('qr,qa->ra', pi, truth) / 6
    pa = joint.sum(0)
    info_a = (joint * np.log(joint / joint.sum(1, keepdims=True) / pa)).sum()
    read = -(pa * np.log(pa)).sum() + (joint * np.log(reader)).sum()
    gap_q.append(price - info_q); gap_a.append(info_a - read)
print(f'\nbounds on 1,000 random tables: price - I(q;r) >= {min(gap_q):.4f}, I(r;a) - (H(a) + E log reader) >= {min(gap_a):.4f}')

# 3. The writer's own probability appears in the reward. Its extra gradient term vanishes.
label = truth.argmax(1)
R = lambda z: beta * np.log(reader[:, label]).T - np.log(soft(z) / m)
J = lambda z: (soft(z) * R(z)).sum(1).mean()
numeric = np.zeros_like(logits)
for i in np.ndindex(logits.shape):
    e = np.zeros_like(logits); e[i] = 1e-5
    numeric[i] = (J(logits + e) - J(logits - e)) / 2e-5
r = R(logits)
policy = pi * (r - (pi * r).sum(1, keepdims=True)) / 6               # E[grad log pi * R], with R held fixed
print(f'gradient with R held fixed against the exact gradient: largest difference {abs(numeric - policy).max():.1e}')

# 4. When does a written step pay for itself?
gain, cost = log2(.95 / .90), log2(1000)
print(f'a step that lifts the right answer from 90% to 95% gains {gain:.3f} bits; copying a three-digit number costs {cost:.1f}: beta > {cost / gain:.0f}')
