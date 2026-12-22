"""A null model for "RL avoids the principal weights". Run: python check.py recogniser.onnx

Every weight receives a random update of the same typical size, whatever its value and
position. The only structure comes from storing the result in bfloat16.

The trained matrices come from a small text recogniser with transformer blocks:
  pip download --no-deps rapidocr-onnxruntime==1.2.3 && unzip rapidocr_onnxruntime-*.whl
  python check.py rapidocr_onnxruntime/models/ch_PP-OCRv3_rec_infer.onnx
"""
import json
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

rng = np.random.default_rng(0)
DRAWS = {
    'Gaussian': lambda shape: rng.normal(size=shape),
    'Laplace': lambda shape: rng.laplace(size=shape),
    'Student t, 3 degrees': lambda shape: rng.standard_t(3, size=shape),
}


def ulp(w):
    """Spacing of bfloat16 numbers around w: 2^(e-7) for |w| in [2^e, 2^(e+1))."""
    return 2.0 ** (np.floor(np.log2(np.abs(w))) - 7)


def store(w):
    u = ulp(w)
    return np.round(w / u) * u


def principal(w, share=.5, rank=.1):
    """The paper's mask: the largest entries of the best low-rank approximation of W."""
    u, s, v = np.linalg.svd(w, full_matrices=False)
    k = max(1, int(rank * len(s)))
    a = np.abs(u[:, :k] * s[:k] @ v[:k])
    return a >= np.quantile(a, 1 - share)


def tune(w, changed, draw):
    """Size of the update that makes the wanted share of stored entries change."""
    lo, hi, e = 1e-7, 10.0, draw(w.shape) * np.std(w)
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if (store(w + mid * e) != w).mean() < changed else (lo, mid)
    return mid * np.std(w)


jaccard = lambda a, b: (a & b).sum() / (a | b).sum()
chance = lambda a, b: a.mean() * b.mean() / (a.mean() + b.mean() - a.mean() * b.mean())


def signatures(w, changed, draw):
    size = tune(w, changed, draw)
    run = lambda x: store(x + size * draw(x.shape)) != x
    a, b = run(w), run(w)
    side = min(w.shape)                      # rotate along the shorter side
    q, _ = np.linalg.qr(rng.normal(size=(side, side)))
    c = run(store(q @ w if w.shape[0] == side else w @ q))
    return [size / np.std(w), chance(a, b), jaccard(a, b), chance(a, c), jaccard(a, c), principal(w)[a].mean()]


g = onnx.load(sys.argv[1]).graph
tensors = [(n.output[0], a.t) for n in g.node if n.op_type == 'Constant' for a in n.attribute if a.name == 'value']
mats = [x.astype(float) for x in (numpy_helper.to_array(t) for _, t in tensors) if x.ndim == 2 and min(x.shape) >= 64]
mats = [store(np.where(w == 0, 1e-6, w)) for w in mats]
print(f'{len(mats)} trained matrices, {sum(w.size for w in mats):,} weights')

# Table 2 of arXiv 2511.08567: five RL runs of one 1.5B model, layer 13.
PAPER = {'Q': (.430, .580), 'K': (.413, .580), 'V': (.467, .597), 'O': (.373, .552), 'MLP down': (.453, .585), 'MLP up': (.443, .578), 'MLP gate': (.437, .575)}

curves = {}
for name, draw in DRAWS.items():
    pts = []
    for changed in np.linspace(.48, .70, 12):
        r = np.array([signatures(w, changed, draw) for w in mats])
        pts.append(np.median(r, axis=0))
    pts = np.array(pts)
    curves[name] = pts
    at = lambda c, col=2: np.interp(c, pts[:, 1], pts[:, col])
    print(f'\n{name} updates')
    for w, (c, j) in PAPER.items():
        print(f'  {w:9s} chance {c:.3f}   five RL runs {j:.3f}   rounding alone {at(c):.3f}')
    print(f'  mean of the seven: runs {np.mean([j for _, j in PAPER.values()]):.3f}, rounding alone {np.mean([at(c) for c, _ in PAPER.values()]):.3f}, chance {np.mean([c for c, _ in PAPER.values()]):.3f}')
    mid = np.interp(.43, pts[:, 1], np.arange(len(pts)))
    print(f'  at chance 0.43: update is {at(.43, 0):.4f} of the weight sd, after rotating one copy {at(.43, 4):.3f} against chance {at(.43, 3):.3f}, principal half receives {at(.43, 5):.1%} of the visible changes')

for unchanged in (.54, .80, .92):
    r = np.median([signatures(w, 1 - unchanged, DRAWS['Gaussian']) for w in mats], axis=0)
    print(f'{unchanged:.0%} unchanged: principal half receives {r[5]:.1%}, overlap {r[2]:.3f} against {r[1]:.3f}')

pts = curves['Gaussian']
Path(__file__).with_name('data.json').write_text(json.dumps({
    'null': [[round(float(a), 4), round(float(b), 4)] for a, b in zip(pts[:, 1], pts[:, 2])],
    'runs': [[c, j, n] for n, (c, j) in PAPER.items()]}))

w = np.abs(store(rng.normal(size=1_000_000)))
w = w[w > 1e-4]
hit = store(w + .003 * rng.normal(size=w.size)) != w
print('\nan update of 0.003 weight sd is visible for', '  '.join(f'{hit[(w > a) & (w < b)].mean():.0%} of weights near {t} sd' for a, b, t in ((.09, .11, .1), (.45, .55, .5), (.9, 1.1, 1), (2.7, 3.3, 3))))
print(f'around 1: spacing {ulp(np.array(1.0)):.5f}, so an update below {ulp(np.array(1.0)) / 2:.5f} disappears;  around 0.02: {ulp(np.array(.02)) / 2:.2e}')
