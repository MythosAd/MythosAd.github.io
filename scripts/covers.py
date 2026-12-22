"""Cover plates. Every plate is computed from the mechanism or formula its article is about.
Run: python scripts/covers.py [slug ...]   (needs numpy, cairocffi, contourpy, scikit-image)"""
import sys, math, pathlib
import numpy as np, cairocffi as cairo

W, H = 1600, 1000
INK, PAPER = '#141413', '#faf9f5'
C = dict(marigold='#e9ba4d', ultra='#3d53b0', moss='#9bab78', rose='#e2aaa3', sky='#a8c5d8', bone='#e2dbc8', night='#1d1d1b')
ROOT = pathlib.Path(__file__).resolve().parent.parent / 'src/content/posts'

def rgb(h): h = h.lstrip('#'); return tuple(int(h[i:i+2], 16) / 255 for i in (0, 2, 4))

class Plate:
    def __init__(s, bg):
        s.sf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H); s.c = cairo.Context(s.sf)
        s.c.set_source_rgb(*rgb(bg)); s.c.paint()
        s.c.set_line_cap(cairo.LINE_CAP_ROUND); s.c.set_line_join(cairo.LINE_JOIN_ROUND)
    def col(s, c, a=1): s.c.set_source_rgba(*rgb(c), a)
    def line(s, pts, c=INK, w=3, a=1, close=False, fill=None, fa=1, dash=None):
        s.c.new_path()
        for i, (x, y) in enumerate(pts): (s.c.move_to if i == 0 else s.c.line_to)(float(x), float(y))
        if close: s.c.close_path()
        if fill: s.col(fill, fa); s.c.fill_preserve() if w else s.c.fill()
        if w: s.c.set_dash(dash or []); s.c.set_line_width(w); s.col(c, a); s.c.stroke(); s.c.set_dash([])
    def dot(s, x, y, r, fill=INK, c=None, w=3, a=1):
        s.c.new_path(); s.c.arc(float(x), float(y), float(r), 0, 2*math.pi)
        if fill: s.col(fill, a); s.c.fill_preserve() if c else s.c.fill()
        if c: s.c.set_line_width(w); s.col(c); s.c.stroke()
    def rect(s, x, y, w, h, fill=None, c=INK, lw=3, a=1, r=0):
        s.c.new_path()
        if r:
            s.c.arc(x+w-r, y+r, r, -math.pi/2, 0); s.c.arc(x+w-r, y+h-r, r, 0, math.pi/2)
            s.c.arc(x+r, y+h-r, r, math.pi/2, math.pi); s.c.arc(x+r, y+r, r, math.pi, 1.5*math.pi); s.c.close_path()
        else: s.c.rectangle(x, y, w, h)
        if fill: s.col(fill, a); s.c.fill_preserve() if lw else s.c.fill()
        if lw: s.c.set_line_width(lw); s.col(c); s.c.stroke()
    def save(s, slug):
        d = ROOT / slug; d.mkdir(parents=True, exist_ok=True)
        from PIL import Image
        im = Image.frombuffer('RGBA', (W, H), bytes(s.sf.get_data()), 'raw', 'BGRA', 0, 1).convert('RGB')
        im.quantize(128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(d / 'cover.png'); print(slug)

def ancora():
    """A seed pool as a graph: curated roots on the inner ring, verified proposals growing outward."""
    p = Plate(C['ultra']); rng = np.random.default_rng(7); cx, cy = W/2, H/2
    def grow(d):
        n = 0 if d >= 6 else rng.choice([0, 1, 2, 3], p=[[.05,.35,.4,.2],[.2,.4,.3,.1],[.32,.38,.25,.05],[.42,.38,.2,0],[.55,.35,.1,0],[.7,.3,0,0]][d])
        ch = [grow(d+1) for _ in range(n)]; return dict(ch=ch, w=max(1, sum(c['w'] for c in ch)), d=d)
    roots = [grow(0) for _ in range(44)]; tot = sum(r['w'] for r in roots); ang = 0
    R = [150, 212, 270, 324, 374, 420, 462]; sx = 1.5
    nodes = []
    def place(n, a0, a1, par):
        a = (a0+a1)/2; n['a'] = a; n['xy'] = (cx + sx*R[n['d']]*math.cos(a), cy + R[n['d']]*math.sin(a)); n['par'] = par; nodes.append(n)
        t = a0
        for c in n['ch']:
            da = (a1-a0)*c['w']/n['w']; place(c, t, t+da, n); t += da
    for r in roots: da = 2*math.pi*r['w']/tot; place(r, ang, ang+da, None); ang += da
    for n in nodes:
        if n['par']:
            q = n['par']; m = (R[n['d']]+R[q['d']])/2
            p.c.new_path(); p.c.move_to(*q['xy'])
            p.c.curve_to(cx+sx*m*math.cos(q['a']), cy+m*math.sin(q['a']), cx+sx*m*math.cos(n['a']), cy+m*math.sin(n['a']), *n['xy'])
            p.col(PAPER, .8); p.c.set_line_width(2.4); p.c.stroke()
    deep = max(nodes, key=lambda n: (n['d'], -abs(n['a']-5.6))); path = []
    while deep: path.append(deep); deep = deep['par']
    for a, b in zip(path, path[1:]):
        m = (R[a['d']]+R[b['d']])/2; p.c.new_path(); p.c.move_to(*b['xy'])
        p.c.curve_to(cx+sx*m*math.cos(b['a']), cy+m*math.sin(b['a']), cx+sx*m*math.cos(a['a']), cy+m*math.sin(a['a']), *a['xy'])
        p.col(C['marigold']); p.c.set_line_width(6); p.c.stroke()
    for n in nodes: p.dot(*n['xy'], 8 if n['d'] == 0 else 5.2, fill=PAPER)
    for n in path: p.dot(*n['xy'], 11, fill=C['marigold'])
    p.save('ancora')

def react_context():
    """Recursive calls, each with its own scope: a rectangle that only its children can see."""
    p = Plate(C['rose']); rng = np.random.default_rng(12)
    def rec(x, y, w, h, d):
        fill = PAPER if d == 5 or min(w, h) < 74 else None
        p.rect(x, y, w, h, fill=fill, lw=3, r=min(14, w/6, h/6))
        if fill or d >= 5: return
        g = 15; x, y, w, h = x+g, y+g, w-2*g, h-2*g; f = rng.uniform(.34, .66)
        if w*rng.uniform(.8, 1.25) > h: a = (w-g)*f; rec(x, y, a, h, d+1); rec(x+a+g, y, w-g-a, h, d+1)
        else: a = (h-g)*f; rec(x, y, w, a, d+1); rec(x, y+a+g, w, h-g-a, d+1)
    rec(170, 110, W-340, H-220, 0); p.save('gipo-react-context')

def rlvr():
    """Curvature as terrain. Solid: least-cost route between two points. Dashed: the direct route."""
    from contourpy import contour_generator; from skimage.graph import route_through_array
    p = Plate(C['sky']); n = 5; X, Y = np.meshgrid(np.arange(0, W+n, n), np.arange(0, H+n, n))
    pk = [(560,330,150,1.05),(880,640,165,1.2),(1130,250,140,1.0),(430,880,130,.75),(830,60,110,.55),(1370,760,150,.9),(130,430,120,.6),(1560,330,100,.45)]
    Z = sum(a*np.exp(-((X-x)**2+(Y-y)**2*1.25)/(2*s*s)) for x, y, s, a in pk)
    cg = contour_generator(X, Y, Z)
    for i, l in enumerate(np.arange(.07, 1.3, .075)):
        for q in cg.lines(l): p.line(q, w=2.2 + (1.6 if i % 4 == 3 else 0), a=.9)
    A, B = (170, 700), (1450, 520)
    edge = np.exp(-np.minimum(np.minimum(X, W-X), np.minimum(Y, H-Y))/28)*60
    path, _ = route_through_array(.3+np.exp(6*Z)/12+edge, (A[1]//n, A[0]//n), (B[1]//n, B[0]//n), fully_connected=True, geometric=True)
    q = np.array(path)[:, ::-1]*n*1.0; k = np.hanning(41); k /= k.sum()
    for j in (0, 1): q[:, j] = np.convolve(np.pad(q[:, j], 20, mode='edge'), k, 'valid')
    q[0], q[-1] = A, B
    p.line([A, B], c=PAPER, w=6, dash=[2, 18]); p.line(q, c=PAPER, w=17); p.line(q, w=9)
    for a in (A, B): p.dot(*a, 17, fill=PAPER, c=INK, w=7)
    p.save('rlvr-off-the-principals')

def gipo():
    """An information bottleneck: every path from question to answer passes through a narrow r."""
    p = Plate(C['marigold']); x = np.linspace(-1, 1, 401); s = np.abs(x)**2.1/(np.abs(x)**2.1+.34*(1-np.abs(x))**1.2+1e-9)
    for y0 in np.linspace(-1, 1, 57): p.line(np.c_[W/2+x*W*.52, H/2+y0*(16+s*430)], w=2.6)
    p.line([(W/2, 210), (W/2, H-210)], w=2.6, dash=[2, 12]); p.dot(W/2, H/2, 31, fill=PAPER, c=INK, w=5); p.save('gipo')

def agent():
    """Plan, execute, reflect, learn: four stations per turn, and each turn starts further out."""
    p = Plate(C['moss']); cx, cy = W/2-20, H/2+6; th = np.linspace(0, 2*math.pi*5.25, 1600); f = lambda t: 15*np.exp(.1085*t)
    for k in range(4):
        a = k*math.pi/2+math.pi/4; p.line([(cx+26*math.cos(a), cy+26*math.sin(a)), (cx+1100*math.cos(a), cy+1100*math.sin(a))], w=2.2, dash=[2, 13])
    p.line(np.c_[cx+1.28*f(th)*np.cos(th), cy+f(th)*np.sin(th)], w=6)
    # stations sit where the spiral meets the spokes
    ph = np.arctan2(f(th)*np.sin(th), 1.28*f(th)*np.cos(th)); u = np.unwrap(ph)
    i = 0
    for k in range(40):
        t = np.interp(math.pi/4+k*math.pi/2, u, th)
        if t >= th[-1]-.02: break
        r = 5+f(t)*.062; p.dot(cx+1.28*f(t)*math.cos(t), cy+f(t)*math.sin(t), r, fill=PAPER if k % 4 else INK, c=INK, w=4)
    p.save('self-improving-research-agent')

def exam():
    """Halfspaces in the plane shatter three points: all eight labelings, each cut by one line."""
    p = Plate(C['bone']); pts = np.array([(-.52, .42), (.56, .34), (.02, -.5)]); g = 34; cw = (W-240-3*g)/4; ch = (H-220-g)/2
    for i in range(8):
        lab = [(i >> b) & 1 for b in range(3)]; x0 = 120+(i % 4)*(cw+g); y0 = 110+(i//4)*(ch+g); s = min(cw, ch)*.5; cx, cy = x0+cw/2, y0+ch/2
        k = sum(lab)
        if k in (0, 3): nrm = np.array([.34, 1.]); nrm /= np.linalg.norm(nrm); off = .74 if k == 0 else -.8
        else:
            odd = lab.index(1) if k == 1 else lab.index(0); o = [j for j in range(3) if j != odd]; e = pts[o[1]]-pts[o[0]]; nrm = np.array([-e[1], e[0]])/np.linalg.norm(e)
            if nrm@(pts[odd]-pts[o[0]]) < 0: nrm = -nrm
            off = (nrm@pts[odd]+nrm@pts[o[0]])/2
            if k == 2: nrm, off = -nrm, -off
        t = np.array([-nrm[1], nrm[0]]); c0 = nrm*off
        p.c.save(); p.c.rectangle(x0, y0, cw, ch); p.c.clip()
        P = lambda v: (cx+v[0]*s, cy+v[1]*s)
        p.line([P(c0-4*t), P(c0+4*t), P(c0+4*t+6*nrm), P(c0-4*t+6*nrm)], w=0, close=True, fill=C['marigold']); p.line([P(c0-4*t), P(c0+4*t)], w=4); p.c.restore()
        p.rect(x0, y0, cw, ch, lw=3)
        for v, l in zip(pts, lab): p.dot(*P(v), 17, fill=INK if l else C['bone'], c=INK, w=4.5)
    p.save('qiuzhen-ai-exam')

def entropy():
    """One softmax over 26 tokens, cooling row by row. Dot area is probability."""
    p = Plate(C['night']); rng = np.random.default_rng(5); n, m = 26, 14; z = rng.normal(0, 1, n); z[16] = z.max()+.42; z[7] = z[16]-.25
    for j, T in enumerate(np.geomspace(6, .115, m)):
        q = np.exp((z-z.max())/T); q /= q.sum()
        for i in range(n): p.dot(130+i*(W-260)/(n-1), 105+j*(H-210)/(m-1), max(1.2, 44*math.sqrt(q[i])), fill=C['marigold'] if i == 16 else PAPER)
    p.save('llm-rl-algorithms')

def mup():
    """Loss against log learning rate at eight widths. Under muP the optimum stays put."""
    p = Plate(C['bone']); x = np.linspace(-3.4, 3.6, 400); n = 8; X = W/2-40+x*250
    p.line([(W/2-40, 90), (W/2-40, H-70)], w=3, dash=[2, 13])
    for i in range(n):
        s = 1.05-.045*i; y = (np.exp(1.25*x*s)-1.25*x*s-1)*(78-3*i); base = 290+i*80; q = [(a, base-b) for a, b in zip(X, y) if base-b > -60]
        p.line(q, w=2.6+i*.85, c=C['ultra'] if i == n-1 else INK)
    for i in range(n): p.dot(W/2-40, 290+i*80, 9+i*.8, fill=PAPER, c=INK, w=4)
    p.save('mup')

def passk():
    """Closed-form advantage of a correct (light) and a wrong (yellow) answer under Pass@k, k = 1..8."""
    p = Plate(C['ultra']); q = np.linspace(.0008, .9992, 900); sy = 185; X = 110+q*(W-220); y0 = H*.5
    p.line([(110, y0), (W-110, y0)], c=PAPER, w=2.4, a=.75)
    for k in range(8, 0, -1):
        w = 1-q; a = w**k; pos = np.sqrt(a/(1-a)); neg = (1-w**(k-1))*pos-w**(k-1)*np.sqrt((1-a)/a); lw = 7 if k == 1 else 3.1
        for v, c in ((neg, C['marigold']), (pos, PAPER)):
            ok = np.abs(v)*sy < H*.6; p.line(np.c_[X, y0-v*sy][ok], c=c, w=lw)
    p.save('pass-at-k-reward')

def hrm():
    """A fast loop nested in a slow one: many low-level steps for every high-level update."""
    p = Plate(C['sky']); t = np.linspace(0, 2*math.pi, 6000); N = 21; R, r = 285, 128
    x = 1.5*(R*np.cos(t))+r*np.cos(N*t); y = R*np.sin(t)+r*np.sin(N*t); p.line(np.c_[W/2+x, H/2+y], w=3.2, close=True)
    p.line(np.c_[W/2+1.5*R*np.cos(t), H/2+R*np.sin(t)], c=PAPER, w=9)
    for k in range(N): a = 2*math.pi*k/N; p.dot(W/2+1.5*R*math.cos(a), H/2+R*math.sin(a), 13, fill=INK)
    p.save('hrm')

def beta():
    """Advantage curves drawn as Beta densities, sliding from Beta(5,2) to Beta(2,5)."""
    p = Plate(C['marigold']); q = np.linspace(0, 1, 500); n = 25; X = 120+q*(W-240); y0 = H-150
    for i, u in enumerate(np.linspace(0, 1, n)):
        a, b = 5-3*u, 2+3*u; B = math.gamma(a)*math.gamma(b)/math.gamma(a+b); f = q**(a-1)*(1-q)**(b-1)/B
        p.line(np.c_[X, y0-f*285], w=7.5 if i in (0, n//2, n-1) else 2.5)
    p.line([(120, y0), (W-120, y0)], w=3); p.save('implicit-reward')

def delta():
    """W_t = W_{t-1} + v_t k_t^T: a state built from rank-one writes. Filled dots are positive entries."""
    p = Plate(C['moss']); rng = np.random.default_rng(3); n = 10; w = np.zeros((n, n)); g = 56; s = (W-200-2*g)/3; y0 = (H-s)/2; mats = []
    for t in range(8):
        w = w+np.outer(rng.normal(0, 1, n)*(rng.random(n) > .35), rng.normal(0, 1, n)*(rng.random(n) > .35))
        if t in (0, 2, 7): mats.append(w.copy())
    mx = np.abs(mats[-1]).max()
    for j, m in enumerate(mats):
        x0 = 100+j*(s+g); p.rect(x0, y0, s, s, fill=PAPER, lw=3)
        for a in range(n):
            for b in range(n):
                r = s/n*.62*math.sqrt(abs(m[a, b])/mx); cx, cy = x0+(b+.5)*s/n, y0+(a+.5)*s/n
                if r > 1: p.dot(cx, cy, min(r, s/n*.47), fill=INK if m[a, b] > 0 else None, c=INK, w=2.6)
    p.save('deltaformer')

def tc0():
    """A threshold circuit: unbounded fan-in, and a depth that does not grow with the input."""
    p = Plate(C['rose']); L = [(34, H-120), (13, H-390), (5, H-650), (1, 115)]; pos = []
    for n, y in L: sp = 0 if n == 1 else {34: 1360, 13: 1130, 5: 720}[n]; pos.append([(W/2-sp/2+(sp*i/(n-1) if n > 1 else 0), y) for i in range(n)])
    for a, b, al, w in zip(pos, pos[1:], (.34, .6, 1), (1.7, 2.2, 3.2)):
        for u in a:
            for v in b: p.line([u, v], w=w, a=al)
    for i, l in enumerate(pos):
        for u in l: p.dot(*u, (9, 20, 24, 30)[i], fill=INK if i == 0 else PAPER, c=INK, w=4)
    p.save('transformer-tc0')

def gfpo():
    """Sample 24 responses, keep the 8 shortest (solid), and learn only from those."""
    p = Plate(C['bone']); rng = np.random.default_rng(21); n, k = 24, 8; L = np.clip(rng.lognormal(5.95, .42, n), 150, 800); x0 = 130; bw = (W-260)/n; keep = np.argsort(L)[:k]; y0 = H-110
    cut = (np.sort(L)[k-1]+np.sort(L)[k])/2
    for i, l in enumerate(L): p.rect(x0+i*bw+8, y0-l, bw-16, l, fill=C['ultra'] if i in keep else None, c=INK, lw=3)
    p.line([(x0-30, y0-cut), (W-100, y0-cut)], w=3.4, dash=[2, 13]); p.save('gfpo')

def unified():
    """Importance weights over 160 tokens. Dark: the product drifts apart. Light: the geometric mean settles."""
    p = Plate(C['sky']); rng = np.random.default_rng(9); T, n = 160, 60; e = rng.normal(0, .16, (n, T))-.0128; S = np.cumsum(e, 1); t = np.arange(1, T+1)
    X = 90+t/T*(W-180); f = 112; m = H*.43
    for s in S: p.line(np.r_[[(90, m)], np.c_[X, m-s*f]], w=2.2, a=.75)
    for s in S[:30]: p.line(np.c_[X, m-s/t*f*13][5:], c=PAPER, w=3.2)
    p.save('unified-rl-alignment')

def compute_multipliers():
    """Power-law loss curves L(C) = E + A(MC)^(-alpha) in log-compute space for M = 1x, 2x, 4x, 8x."""
    p = Plate(C['night']); x = np.linspace(0, 10, 500); a = .22; E = .58; A = 1.20
    x0, x1, y_top, y_bot = 120, W-120, 105, 855
    sx = lambda u: x0 + u/10*(x1-x0); sy = lambda L: y_bot - (L-E)/1.22*(y_bot-y_top)
    # Faint octave guides and entropy floor
    for u in range(11): p.line([(sx(u), 90), (sx(u), y_bot)], c=PAPER, w=1.6, a=.12)
    p.line([(x0-25, y_bot), (x1+25, y_bot)], c=PAPER, w=2.8, a=.5, dash=[4, 15])
    # Shifted loss curves for M = 1x, 2x, 4x, 8x (k = 0..3)
    ks = [0, 1, 2, 3]
    styles = [(PAPER, 3.4, .45), (PAPER, 4.2, .70), (PAPER, 5.2, .92), (C['marigold'], 7.8, 1.0)]
    for k, (col, w, al) in zip(ks, styles):
        L = E + A * (2.0 ** (-a * (x + k)))
        pts = [(sx(u), sy(v)) for u, v in zip(x, L) if sy(v) >= 65]
        p.line(pts, c=col, w=w, a=al)
    # Equal-loss rungs showing three equal 2x horizontal shifts compounding to 8x
    for idx, u_base in enumerate((3.7, 6.3, 9.1)):
        Lstar = E + A * (2.0 ** (-a * u_base))
        ys = sy(Lstar); hero = idx == 1
        p.line([(sx(u_base - 3), ys), (sx(u_base), ys)], c=C['marigold'] if hero else PAPER, w=4.4 if hero else 2.5, a=.95 if hero else .48, dash=None if hero else [3, 12])
        for k in ks:
            u = u_base - k
            r = (14.5 if k == 3 else 11) if hero else (10.5 if k == 3 else 8)
            fill = C['marigold'] if k == 3 else (C['night'] if k == 0 else PAPER)
            stroke = C['night'] if k == 3 else (PAPER if k == 0 else C['night'])
            p.dot(sx(u), ys, r, fill=fill, c=stroke, w=3.8 if hero else 3)
    p.save('compute-multipliers')

ALL = dict(ancora=ancora, react_context=react_context, rlvr=rlvr, gipo=gipo, agent=agent, exam=exam, entropy=entropy, mup=mup, passk=passk, hrm=hrm, beta=beta, delta=delta, tc0=tc0, gfpo=gfpo, unified=unified, compute_multipliers=compute_multipliers)
if __name__ == '__main__':
    for k in (sys.argv[1:] or ALL): ALL[k]()
