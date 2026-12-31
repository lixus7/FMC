"""Figure 4. Calibration lowers the C-FID most where the bias is large, and the self-check selects models that benefit."""

from types import SimpleNamespace

from style import *

D = DATA["f04"]
keys = dict(a=dict(v="v"), b=dict(x="x", y="y", u="unipc", on="on"), c=dict(val="val", test="test", kept="kept"))
rows = dict(a=D["a"]["cells"], b=D["b"], c=D["c"])
a_, b_, c_ = (
    SimpleNamespace(
        fam=np.array([r["fam"] for r in rows[p]]), **{k: np.array([r[q] for r in rows[p]]) for k, q in keys[p].items()}
    )
    for p in "abc"
)
for q in (a_, b_, c_):
    q.hi = np.isin(q.fam, HIGH)
W, H = 486, 162.72
F = Fig(W, H)
NB, END = 10, 0.02
RAMP = colormap(["#fbdcae", "#f6bd78", "#ec8f3c", FMC, "#b34c03", FMCP, "#5b2601"])
COL = [to_hex(RAMP(i / (NB - 1))) for i in range(NB)]


def col(r):
    return COL[int(np.clip(np.floor(NB * np.log(r) / np.log(END) + 1e-9), 0, NB - 1))]


def mark(x, y, r, hi, full, s=2.7, z=8):
    c = col(r)
    k = dict(fc=c if full else "white", ec="white" if full else UNI, lw=0.35 if full else 0.9, z=z)
    q = s if full else s - 0.45
    if hi and not full:
        k.update(fc="none", z=z + 0.5)
    if hi:
        F.dot(x, y, q, **k)
    else:
        q *= 1.14
        F.poly([(x - q, y - 0.72 * q), (x + q, y - 0.72 * q), (x, y + q)], joinstyle="miter", **k)


Y0, YT = 44, 149.5
AH = YT - Y0
# ---------------------------------------------------------------- (a) 66 settings of FMC+, sorted, hanging from 1
X0, PW = 31, 181
a = Ax(F, X0, Y0, PW, AH, (-1.4, 66.4), (0.0162, 1.44), logy=True)
a.yticks((1, 0.3, 0.1, 0.03))
a.grid(ys=(0.3, 0.1, 0.03))
bw = PW / 67.8
o = np.lexsort((np.arange(66), -a_.v))
y1 = a.y(1)
for i, j in enumerate(o):
    v = min(a_.v[j], 1)
    F.rect(a.x(i) - 0.45 * bw, a.y(v), 0.9 * bw, y1 - a.y(v), fc=col(v), z=4)
    if not a_.hi[j]:
        x = a.x(i)
        F.poly([(x - 1.2, y1 + 1.6), (x + 1.2, y1 + 1.6), (x, y1 + 4.0)], fc=MUTE, z=6)
xl = max(a.x(i) for i, j in enumerate(o) if not a_.hi[j])
F.text(xl + 4.5, y1 + 1.75, "Low-bias families", 8, MUTE)
F.line([X0, X0 + PW], [y1] * 2, INK, 0.8, z=6)
G = D["a"]["geomean"]
F.line([X0, X0 + PW], [a.y(G["v"])] * 2, INK, 0.8, (0, (4, 2)), z=6)
F.text(X0 + 3, a.y(G["v"]) - 8.4, f"Geometric mean {G['s']}", 8.2, bg="white", pad=0.6)
F.frame(X0, Y0, PW, AH)
F.text(6.0, (Y0 + YT) / 2, "C-FID relative to UniPC", 8.2, rot=90, ha="c", mid=True)
F.text(X0 + PW / 2, Y0 - 9.6, "Held-out settings, sorted", 8.2, ha="c")
sx, sw = X0 + 37.5, 6.0
for k, f in enumerate(FAMS):  # the eleven settings of every family and their geometric mean
    y = Y0 + 55.2 - 9.7 * k
    v = np.sort(a_.v[a_.fam == f])[::-1]
    F.rect(X0 + 1, y - 4.8, sx + 11 * sw + 22 - X0 - 1, 9.6, fc="white", z=3.5)
    F.text(sx - 3.5, y, SHORT[f], 8, ha="r", mid=True)
    for m, r in enumerate(v):
        F.rect(sx + sw * m, y - 2.9, sw - 0.5, 5.8, fc=col(min(r, 1)), z=5)
    F.text(sx + 11 * sw + 3, y, D["a"]["fam"][f]["s"], 8, mid=True, weight="bold" if f in HIGH else "normal")
# ---------------------------------------------------------------- (b) and (c)
b = Ax(F, 248, Y0, 107, AH, (0.68, 640), (0.68, 170), True, True)
c = Ax(F, 391, Y0, 92, AH, (0.030, 2.6), (0.030, 3.2), True, True)
t = np.array([0.001, 5000.0])
b.grid((1, 10, 100), (1, 10, 100))
c.grid((0.1,), (0.1, 1))
b.xticks((1, 10, 100))
b.yticks((1, 10, 100))
c.xticks((0.1, 1))
c.yticks((0.1, 1))
for q, f in ((b, 1), (c, 1), (b, 0.1)):
    (l,) = (F.line(q.x(t), q.y(f * t), INK, 0.8, (0, (4, 2)) if f == 1 else (0, (1, 1.7)), z=3),)
    l.set_clip_path(Rectangle((q.x0, q.y0), q.w, q.h, transform=F.ax.transData))
F.line([c.x(D["margin"]["v"])] * 2, [Y0, YT], "#8c8c8c", 0.9, z=3)
for S, q, s in ((b_, b, 2.7), (c_, c, 2.0)):
    X, Y, R_, ON = (S.x, S.y, S.y / S.u, S.on) if q is b else (S.val, S.test, S.test, S.kept)
    for k in np.random.default_rng(3).permutation(len(X)):
        mark(q.x(X[k]), q.y(Y[k]), R_[k], S.hi[k], ON[k], s)
F.frame(b.x0, Y0, b.w, AH)
F.frame(c.x0, Y0, c.w, AH)
F.text(b.x(1.05), b.y(88), "<i>y</i> = <i>x</i>", 8.2, mid=True, bg="white", pad=0.5)
F.text(b.x(17.5), b.y(1.02), "10× lower", 8.2, mid=True, bg="white", pad=0.5)
F.text(c.x0 + 4, YT - 8, f"<i>r</i> = {D['r']['s']}", 8.2, mid=True, bg="white", pad=0.5)
F.text(c.x(D["margin"]["v"]) - 2.6, Y0 + 7, D["margin"]["s"], 8.2, ha="r", mid=True, bg="white", pad=0.5)
F.text(b.x0 + b.w / 2, Y0 - 20.2, "Full-length (<i>T</i> steps)", 8.2, ha="c")
F.text(b.x0 - 22.4, (Y0 + YT) / 2, "FMC (20 NFE)", 8.2, rot=90, ha="c", mid=True)
F.text(c.x0 + c.w / 2, Y0 - 20.2, "Validation ratio", 8.2, ha="c")
F.text(c.x0 - 20.5, (Y0 + YT) / 2, "Test ratio", 8.2, rot=90, ha="c", mid=True)
for x, s in (
    (X0 + PW / 2, f"(a) {PLUS} on held-out models"),
    (b.x0 + b.w / 2, "(b) C-FID relative to real data"),
    (c.x0 + c.w / 2, "(c) Self-check"),
):
    F.text(x, YT + 4.6, s, 8.8, ha="c")
# ---------------------------------------------------------------- keys below: the scale under (a), the open mark under each panel, the shapes under both
q = 5.2
n = 8.6
x = X0 + PW / 2 - n * NB / 2
F.text(x - 3.5, q + 11.6, "1", 8, ha="r", mid=True)
F.text(x + n * NB + 3, q + 11.6, "0.02", 8, mid=True)
F.text(X0 + PW / 2, q, "C-FID relative to UniPC", 8.2, ha="c", mid=True)
for k, cc in enumerate(COL):
    F.rect(x + n * k, q + 8.4, n - 0.4, 6.2, fc=cc)


def tri(x, y, s=3.0, **k):
    F.poly([(x - s, y - 0.72 * s), (x + s, y - 0.72 * s), (x, y + s)], joinstyle="miter", **k)


def key(xc, y, items, gap=11, pad=5.4):
    """marks and words centred on xc: items = [(shape, filled, word)]"""
    w = [2 * pad + (width(s, 8.2) - pad + 3) for _, _, s in items]
    x = xc - (sum(w) + gap * (len(w) - 1)) / 2
    for (sh, full, s), v in zip(items, w):
        k = dict(fc=MUTE) if full == 1 else dict(fc=FMC) if full == 2 else dict(fc="white", ec=UNI, lw=1.0)
        if sh == "o":
            F.dot(x + 2.7, y, 2.7 if full else 2.3, **k)
        else:
            tri(x + 3, y - 0.2, **k)
        F.text(x + 8.2, y, s, 8.2, mid=True)
        x += v + gap


key(b.x0 + b.w / 2 - 5, q + 11.6, [("o", 2, "Selected for all 3 models"), ("o", 0, "For fewer")], gap=8)
key(c.x0 + c.w / 2 + 1, q + 11.6, [("o", 2, "Selected"), ("o", 0, "UniPC kept")], gap=8)
F.line([379.5] * 2, [q + 6.4, q + 16.8], "#a8a8a8", 0.6)  # the two keys belong to their own panels
key((b.x0 + c.x0 + c.w) / 2, q, [("o", 1, "High-bias families"), ("t", 1, "Low-bias families")], gap=22)
F.save(__file__)
