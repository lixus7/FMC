"""Figure 7. Ablations on 42 development models. Shorter is better."""

from style import *

D = DATA["f07"]
ROW = {r["id"]: r for r in D["rows"]}
V = {k: r["v"] for k, r in ROW.items()}
S = {k: r["s"] for k, r in ROW.items()}
IDS = list(ROW)
U = {k: r["uncalibrated"]["v"] for k, r in ROW.items() if "uncalibrated" in r}
SU = {k: r["uncalibrated"]["s"] for k, r in ROW.items() if "uncalibrated" in r}
REF = V["ref"]


def un(k):
    return U.get(k, 1.0)  # level without calibration: UniPC itself in the first four groups


W, H = 234, 200.88
N2 = dict(
    fmc=("Per", "frequency"),
    ref=("4 bands", "(reference)"),
    b1=("1 band", ""),
    power=("Power", "only"),
    mean=("Mean", "only"),
    pre=("Before", "network"),
    post=("After", "corrector"),
    final=("Final", "sample"),
    p64k=("<i>n</i> =", "65,536"),
    p1k=("<i>n</i> =", "1,024"),
    dpm=("DPM-", "Solver++"),
    u50=("UniPC,", "50 NFE"),
    ddim=("DDIM", ""),
    full=("Full-", "length"),
)


def P(cx, cy, r, a):
    return (cx + r * np.cos(np.radians(a)), cy + r * np.sin(np.radians(a)))


def ringpts(cx, cy, r0, r1, a0, a1, n=None):
    n = n or max(3, int(abs(a1 - a0) / 1.5) + 2)
    t = np.radians(np.linspace(a0, a1, n))
    co, si = np.cos(t), np.sin(t)
    return np.r_[np.c_[cx + r1 * co, cy + r1 * si], np.c_[cx + r0 * co, cy + r0 * si][::-1]]


def ring(F, cx, cy, r0, r1, a0, a1, fc="none", ec="none", lw=0, z=4, **k):
    return F.poly(ringpts(cx, cy, r0, r1, a0, a1), fc=fc, ec=ec, lw=lw, z=z, joinstyle="round", **k)


N2["fmc"] = ("Per freq.", "(FMC)")
F = Fig(W, H)
cx, cy, r0, u = 117, 21, 29, 56
gap = 4.4
a0 = (180 - 4 * gap) / 14
ORDER = ["p64k", "p1k", "pre", "post", "final", "dpm", "ddim", "u50", "full", "fmc", "ref", "b1", "power", "mean"]
GCOL = {
    "Pilot size": "#7b93da",
    "Placement": "#5fc4b3",
    "Base solver": "#efd25a",
    "Granularity": "#ea7c66",
    "Matched moments": "#c173b8",
}
COL = {k: GCOL[ROW[k]["group"]] for k in ORDER}  # cells, one colour per group
GC = {
    "Pilot size": "#4c5fb4",
    "Placement": "#13847c",
    "Base solver": "#8a7a00",
    "Granularity": "#c84a2b",
    "Matched moments": "#a03c8c",
}
a, pos, prev = 180, {}, None
for k in ORDER:
    g = ROW[k]["group"]
    if prev and g != prev:
        a -= gap
    pos[k] = (a, a - a0)
    a -= a0
    prev = g


def R(v):
    return r0 + u * v


mid = {k: np.mean(p) for k, p in pos.items()}
FLIP = {
    k: ROW[k]["group"] in ("Pilot size", "Placement") for k in ORDER
}  # the reading direction changes between two groups, never inside one


def ray(k, r, s, c, out=True, off=0.0, weight="normal", size=8):
    """text along the ray of a cell, from radius r outwards (out) or ending there; off = shift across the ray, to the upper side of the text"""
    rot = mid[k] - (180 if FLIP[k] else 0)
    q = np.radians(rot + 90)
    x, y = P(cx, cy, r, mid[k])
    s_ = off - 0.33 * size
    F.text(
        x + s_ * np.cos(q),
        y + s_ * np.sin(q),
        s,
        size,
        c,
        ha=("r" if FLIP[k] else "l") if out else ("l" if FLIP[k] else "r"),
        weight=weight,
        rot=rot,
        z=20,
    )


def arc(v, lw, ls, z=6):
    t = np.radians(np.linspace(0, 180, 361))
    F.line(cx + R(v) * np.cos(t), cy + R(v) * np.sin(t), "#1c1c1c", lw, ls, z=z)


DASH, DOT = (0, (3.2, 1.8)), (0, (1.5, 1.4))
for k in ORDER:
    b1, b2 = pos[k]
    c = COL[k]
    wt = "bold" if k == "fmc" else "normal"
    ring(F, cx, cy, r0, R(un(k)), b2, b1, fc=light(c, 0.70), ec="white", lw=0.9, z=3)
    ring(F, cx, cy, r0, R(V[k]), b2, b1, fc=c, ec="white", lw=0.9, z=4)
    ray(k, R(min(V[k], REF)) - 3.0, S[k], "#1c1c1c", out=False, weight=wt)
    if k in U:
        ray(k, R(U[k]) - 3.2, SU[k], "#4d4d52", out=False)
    ls = [s for s in N2[k] if s]
    for i, s in enumerate(ls):
        ray(k, R(max(un(k), 1)) + 4.5, s, INK, off=((len(ls) - 1) / 2 - i) * 8.4, weight=wt)
arc(1, 1.0, DASH)
arc(REF, 0.75, DOT)
# tree
G = "#8b8b93"
r1, r2 = 11.5, 21
for g in GC:
    m = [mid[k] for k in ORDER if ROW[k]["group"] == g]
    c = np.mean(m)
    F.line(*zip(P(cx, cy, r1, c), P(cx, cy, r2 - 4, c)), G, 0.8, z=5)
    t = np.radians(np.linspace(min(m), max(m), 30))
    F.line(cx + (r2 - 4) * np.cos(t), cy + (r2 - 4) * np.sin(t), G, 0.8, z=5)
    for q in m:
        F.line(*zip(P(cx, cy, r2 - 4, q), P(cx, cy, r0 - 0.6, q)), G, 0.8, z=5)
    pos[g] = c
t = np.radians(np.linspace(pos["Matched moments"], pos["Pilot size"], 60))
F.line(cx + r1 * np.cos(t), cy + r1 * np.sin(t), G, 0.8, z=5)
F.line([cx, cx], [cy, cy + r1], G, 0.8, z=5)
F.dot(cx, cy, 2.6, fc=G, ec="white", lw=0.6, z=6)
F.text(cx, cy - 12.5, "Reference", 8.2, INK, ha="c")
# scale on the base line: the inner ring is 0, the two arcs are the reference and UniPC
for v, s in ((0, "0"), (REF, S["ref"]), (1, "1")):
    x = cx - R(v)
    F.line([x, x], [cy - 0.5, cy - 2.5], INK, 0.7, z=7)
    F.text(x, 12.6, s, 8, INK, ha="c")
F.text(2, 3.6, "Pilot size", 9.4, GC["Pilot size"], weight="bold")
F.text(W - 2, 3.6, "Matched moments", 9.4, GC["Matched moments"], ha="r", weight="bold")
F.text(6, 138, "Placement", 9.4, GC["Placement"], weight="bold")
F.text(W - 6, 140, "Granularity", 9.4, GC["Granularity"], ha="r", weight="bold")
F.text(cx, 181, "Base solver", 9.4, GC["Base solver"], ha="c", weight="bold")  # over the middle of its group
# key
x0, y0 = 4, 193
F.line([x0, x0 + 14], [y0, y0], "#1c1c1c", 1.0, DASH)
F.text(x0 + 18, y0, "UniPC (20 NFE)", 8.2, mid=True)
F.line([x0, x0 + 14], [y0 - 11] * 2, "#1c1c1c", 0.75, DOT)
F.text(x0 + 18, y0 - 11, "Reference", 8.2, mid=True)
for i, (f, n) in enumerate([(lambda c: c, "Calibrated"), (lambda c: light(c, 0.70), "Not calibrated")]):
    y = y0 - 11 * (i + 2)
    for j, k in enumerate(["p64k", "post", "u50", "ref", "mean"]):
        F.rect(x0 + 2.8 * j, y - 3, 2.8, 6, fc=f(COL[k]))
    F.text(x0 + 18, y, n, 8.2, mid=True)
F.arrow(W - 60, y0 + 3.6, W - 65.5, y0 - 4.2, INK, 0.9, 3.2, 2.8)
F.text(W - 2, y0, "Shorter is better", 8.2, INK, ha="r", mid=True)
F.save(__file__)
