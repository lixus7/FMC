"""Figure 2. Where the bias comes from and what the calibration removes."""

from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from scipy.interpolate import RegularGridInterpolator

from style import *


def overlay(fig, zorder=5):
    w, h = fig.get_size_inches() * 72
    O = fig.add_axes([0, 0, 1, 1], zorder=zorder)
    O.set_xlim(0, w)
    O.set_ylim(0, h)
    O.axis("off")
    O.patch.set_visible(False)
    return O


def panel(fig, x, y, w, h, **kw):
    W, H = fig.get_size_inches() * 72
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def at(O, ax, x, y):
    return O.transData.inverted().transform(ax.transData.transform((x, y)))


def rbox(O, x, y, w, h, r=6, ec="#000000", lw=1.0, fc="white", zorder=0, **kw):
    p = FancyBboxPatch(
        (x + r, y + r),
        w - 2 * r,
        h - 2 * r,
        boxstyle=f"round,pad={r},rounding_size={r}",
        fc=fc,
        ec=ec,
        lw=lw,
        zorder=zorder,
        mutation_scale=1,
        **kw,
    )
    O.add_patch(p)
    return p


class Cam:
    """perspective view of a box in overlay points: p = cam(x, y, z) gives an (n, 2) array.
    box = side lengths, lim = ((x0, x1), (y0, y1), (z0, z1)) in data units, at = overlay position of the box centre, s = points per unit length
    """

    def __init__(self, at, s, box, lim, az=-60, el=25, dist=7.0):
        a, e = np.radians(az), np.radians(el)
        self.at, self.s, self.box, self.lim, self.dist = (
            np.array(at, float),
            s,
            np.array(box, float),
            np.array(lim, float),
            dist,
        )
        self.u, self.v, self.w = (
            np.array([-np.sin(a), np.cos(a), 0]),
            np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)]),
            np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]),
        )

    def __call__(self, x, y, z):
        q = np.stack(
            [
                np.ravel(c)
                for c in np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
            ],
            1,
        )
        q = ((q - self.lim[:, 0]) / (self.lim[:, 1] - self.lim[:, 0]) - 0.5) * self.box
        f = self.dist / (self.dist - q @ self.w)
        return np.stack([q @ self.u * f, q @ self.v * f], 1) * self.s + self.at

    def one(self, x, y, z):
        return self(x, y, z)[0]


def poly(O, pts, fc, ec="none", lw=0, zorder=1, **kw):
    ec = fc if ec == "face" else ec
    p = Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=zorder, **kw)
    O.add_patch(p)
    return p


def seg(O, a, b, **kw):
    kw = dict(dict(color="#000000", lw=0.7, zorder=3, solid_capstyle="butt"), **kw)
    O.plot([a[0], b[0]], [a[1], b[1]], **kw)


D = DATA["f02"]
SH = META["short"]
C, T, G, F, DR = D["curve"], D["total"], D["growth"], D["final"], D["drift"]
INK, HI = "#1a1a1a", "#d40c0c"

UNI, FULL, OURS = "#377eb8", "#939393", "#d95f03"
HOT = colormap(["#e3eef7", "#b5d2e8", "#7fb0d8", "#4a8cc2", "#2b659c", "#183f68"])
MID = colormap(["#efefef", "#d9d9d9", "#bdbdbd", "#a0a0a0", "#7d7d7d"])
COOL = colormap(["#fde3c8", "#fbbf85", "#f1913d", "#d95f03", "#a84a02"])
FLOOR_H, FLOOR_C = "#eaf2f9", "#fdeedd"

rem = sorted((F[f]["removed_pct"]["v"], F[f]["removed_pct"]["s"]) for f in F)
H = 144.0
fig = plt.figure(figsize=(6.75, H / 72))
U = overlay(fig, 5)
PANE_L, PANE_R, GRID = "#f9f9f9", "#f0f0f0", "#d9d9d9"


def room(cam, xt, yt, zt, floor, zo=0):
    """back panes, grid and axis lines of the box, as in the reference"""
    (x0, x1), (y0, y1), (z0, z1) = cam.lim
    poly(U, cam([x0] * 4, [y0, y1, y1, y0], [z0, z0, z1, z1]), PANE_L, GRID, 0.4, zo)
    poly(U, cam([x0, x1, x1, x0], [y1] * 4, [z0, z0, z1, z1]), PANE_R, GRID, 0.4, zo)
    for a, b, c in floor:
        poly(U, cam([x0, x1, x1, x0], [a, a, b, b], [z0] * 4), c, "none", 0, zo)
    g = dict(color=GRID, lw=0.4, zorder=zo + 0.1)
    f = dict(g, color=mix(floor[0][2], "#000000", 0.09))
    for x in xt:
        seg(U, cam.one(x, y1, z0), cam.one(x, y1, z1), **g)
        seg(U, cam.one(x, y0, z0), cam.one(x, y1, z0), **f)
    for y in yt:
        seg(U, cam.one(x0, y, z0), cam.one(x0, y, z1), **g)
        seg(U, cam.one(x0, y, z0), cam.one(x1, y, z0), **f)
    for z in zt:
        seg(U, cam.one(x0, y0, z), cam.one(x0, y1, z), **g)
        seg(U, cam.one(x0, y1, z), cam.one(x1, y1, z), **g)
    for a, b in (((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y1, z0)), ((x1, y1, z0), (x1, y1, z1))):
        seg(U, cam.one(*a), cam.one(*b), color="#000000", lw=0.7, zorder=zo + 60, solid_capstyle="round")


def tick(p, d, s, off, L=2.2, **kw):
    """tick across the axis at p in direction d (unit vector), label s at p + off"""
    d = np.array(d) / np.hypot(*d)
    seg(U, p - d * L * 0.35, p + d * L, color="#000000", lw=0.6, zorder=61)
    U.text(
        p[0] + off[0],
        p[1] + off[1],
        s,
        **dict(dict(fontsize=6.3, color=INK, ha="center", va="center", zorder=62), **kw),
    )


def cap(x, parts, y=3.2, fs=8):
    """caption below a panel, centred on x; parts = [(text, colour), ...] (coloured names as in the reference)"""
    r = fig.canvas.get_renderer()
    t = [U.text(0, y - math_rise(s, fs), s, fontsize=fs, color=c, va="baseline") for s, c in parts]
    w = [a.get_window_extent(r).width * 72 / fig.dpi for a in t]
    sp = 2.0
    q = x - (sum(w) + sp * (len(w) - 1)) / 2
    for a, b in zip(t, w):
        a.set_x(q)
        q += b + sp


# ---------------------------------------------------------------- (a) three spectra as solid ribbons
k = np.arange(129)
ZM = 4.7
cam = Cam((85, 84), 59, (2.05, 1.35, 1.12), ((0, 128), (0, 3), (0, ZM)), az=-63, el=25, dist=7.5)
room(cam, [0, 32, 64, 96, 128], [], [0, 1, 2, 3, 4], [(0, 1.08, FLOOR_C), (1.08, 3, FLOOR_H)])


def faces(c, y0, d, cm, lo, hi, zo, base):
    """solid ribbon with front face y = y0 and depth d; pale base up to the training level 1, colour by height above it"""
    xf = np.linspace(0, 128, 128 * 5 + 1)
    cf = np.interp(xf, k, c)

    def col(z, s=0.0, m=1.0):
        return mix(to_hex(cm(np.clip((z - lo) / (hi - lo), 0, m))), "#ffffff" if s > 0 else "#000000", abs(s))

    b = np.minimum(cf, 1.0)
    poly(U, np.vstack([cam(xf, y0, 0), cam(xf, y0, b)[::-1]]), base, "none", 0, zo)
    poly(U, cam([128] * 4, [y0, y0 + d, y0 + d, y0], [0, 0, 1, 1]), mix(base, "#000000", 0.06), "none", 0, zo)
    Z = zo + 20  # everything above the plane
    cs = np.convolve(np.pad(c, 4, "edge"), np.ones(9) / 9, "valid")  # colour only; the shape uses c
    for i in range(128):
        m = (c[i] + c[i + 1]) / 2
        mc = (cs[i] + cs[i + 1]) / 2
        q = cam([i, i + 1, i + 1, i], [y0, y0, y0 + d, y0 + d], [c[i], c[i + 1], c[i + 1], c[i]])
        poly(
            U,
            q,
            col(mc, np.clip(0.34 - 0.35 * (c[i + 1] - c[i]), 0.14, 0.52), 0.7),
            "face",
            0.25,
            Z if m > 1 else zo + 0.1,
        )
    for z in np.linspace(1, hi, 25)[:-1]:
        on = np.concatenate([[False], cf > z, [False]])
        e = np.flatnonzero(np.diff(on.astype(int)))
        for a, b in zip(e[::2], e[1::2]):
            if b - a > 1:
                poly(U, np.vstack([cam(xf[a:b], y0, z), cam(xf[a:b], y0, cf[a:b])[::-1]]), col(z), "none", 0, Z + 0.2)
    for z in np.linspace(1, c[-1], 9)[:-1]:
        poly(U, cam([128] * 4, [y0, y0 + d, y0 + d, y0], [z, z, c[-1], c[-1]]), col(z, -0.12), "none", 0, Z + 0.3)
    p = cam(k, y0, c)
    U.plot(
        p[:, 0], p[:, 1], color=mix(to_hex(cm(1.0)), "#000000", 0.1), lw=0.65, zorder=Z + 0.4, solid_joinstyle="round"
    )


full, uni, fmc = (np.array(C[q]) for q in ("full", "unipc", "fmc"))
for c, y0, cm, hi, zo in ((full, 2.2, MID, 4.5, 5), (uni, 1.3, HOT, 4.3, 7), (fmc, 0.32, COOL, 1.4, 9)):
    faces(c, y0, 0.46, cm, 1 if hi > 2 else 0.85, hi, zo, mix(FLOOR_H if hi > 2 else FLOOR_C, "#ffffff", 0.35))
poly(U, cam([0, 128, 128, 0], [0, 0, 3, 3], [1] * 4), mix(OURS, "#ffffff", 0.72), "none", 0, 19, alpha=0.28)
for q, z_ in ((cam([128, 0, 0, 128], [3, 3, 0, 0], [1] * 4), 19.5), (cam([128, 128], [0, 3], [1] * 2), 45)):
    U.plot(
        q[:, 0], q[:, 1], color=INK, lw=0.65, ls=(0, (3, 1.8)), zorder=z_
    )  # the right edge lies in front of the end faces
for v in (0, 32, 64, 96, 128):
    p = cam.one(v, 0, 0)
    tick(p, cam.one(v, -0.3, 0) - p, f"{v}", (-3.2, -5.6))
for v in (0, 1, 2, 3, 4):
    p = cam.one(128, 3, v)
    tick(p, (1, -0.12), f"{v}", (6.4, -0.4))


def along(cam, a, b, s, off, **kw):
    """axis label parallel to the projected axis from a to b, moved outwards by off points"""
    p, q = cam.one(*a), cam.one(*b)
    d = q - p
    t = np.degrees(np.arctan2(d[1], d[0]))
    m = (p + q) / 2 + np.array([d[1], -d[0]]) / np.hypot(*d) * off
    U.text(
        m[0],
        m[1],
        s,
        rotation=t,
        rotation_mode="anchor",
        **dict(dict(fontsize=6.8, ha="center", va="center", color=INK, zorder=62), **kw),
    )


def star(p, zo=70, s=8.2):
    U.plot(*p, marker="*", ms=s, mfc="#f6c418", mec="#000000", mew=0.6, zorder=zo)


along(cam, (0, 0, 0), (128, 0, 0), "Frequency index", 15.5)
p = cam.one(128, 3, 2.6)
U.text(p[0] + 15.5, p[1], "Relative power", rotation=90, fontsize=6.8, ha="center", va="center", color=INK, zorder=62)

# ---------------------------------------------------------------- (b) six families along the path
order = sorted(FAMS, key=lambda f: G[f]["v"])
Z = np.log10([DR[f]["mean"] for f in order])
n = np.arange(1, 21)
camb = Cam(
    (247, 84),
    59,
    (1.42, 1.5, 1.12),
    ((-0.2, 21.2), (-0.45, 5.45), (np.log10(0.0026), np.log10(0.42))),
    az=-63,
    el=25,
    dist=7.5,
)
xb, yb, zb = camb.lim
f0 = zb[0]
room(camb, [1, 5, 10, 15, 20], range(6), np.log10([0.01, 0.1]), [(yb[0], yb[1], FLOOR_H)])
sub = 3
Xi, Yi = np.linspace(1, 20, 19 * sub + 1), np.linspace(
    0, 5, 5 * sub + 1
)  # straight lines between the 6 x 20 means, only to shade the facets smoothly
S = RegularGridInterpolator((np.arange(6), n), Z)(np.stack(np.meshgrid(Yi, Xi, indexing="ij"), -1))
lo, hi = Z.min() - 0.1, Z.max()
cs = (
    plt.figure().add_subplot().contour(Xi, Yi, S, levels=np.log10([0.01, 0.03, 0.1]))
)  # contour lines of the same means, drawn on the floor
for i, seqs in enumerate(cs.allsegs):
    for q in seqs:
        p = camb(q[:, 0], q[:, 1], f0)
        U.plot(p[:, 0], p[:, 1], color=to_hex(HOT((0.42, 0.62, 0.85)[i])), lw=0.8, zorder=3)
plt.close(plt.gcf())
plt.figure(fig.number)
for j in range(len(Yi) - 1)[::-1]:
    for i in range(len(Xi) - 1):
        z = [S[j, i], S[j, i + 1], S[j + 1, i + 1], S[j + 1, i]]
        poly(
            U,
            camb([Xi[i], Xi[i + 1], Xi[i + 1], Xi[i]], [Yi[j], Yi[j], Yi[j + 1], Yi[j + 1]], z),
            to_hex(HOT(np.clip((np.mean(z) - lo) / (hi - lo), 0, 1))),
            "face",
            0.25,
            20,
        )
for y in range(6):
    p = camb(n, y, Z[y])
    U.plot(p[:, 0], p[:, 1], color=mix(UNI, "#000000", 0.45), lw=0.7, zorder=21, solid_joinstyle="round")
for x in range(1, 21):
    p = camb(x, np.arange(6), Z[:, x - 1])
    U.plot(p[:, 0], p[:, 1], color="#ffffff", lw=0.3, alpha=0.6, zorder=20.5)
for y, f in enumerate(order):
    p = camb.one(xb[1], y, f0)
    tick(
        p, camb.one(xb[1] + 1, y, f0) - p, SH[f], (4.2, -4.8 + (-0.6 if "$" in SH[f] else 0)), ha="left", va="baseline"
    )
    t = U.texts[-1]
    w = t.get_window_extent(fig.canvas.get_renderer()).width * 72 / fig.dpi
    U.text(
        p[0] + 4.2 + w + 1.6,
        p[1] - 4.8,
        f'×{G[f]["s"]}',
        fontsize=6.3,
        weight="bold" if y in (0, 5) else "normal",
        color=HI if y in (0, 5) else INK,
        ha="left",
        va="baseline",
        zorder=62,
    )
for v in (1, 5, 10, 15, 20):
    p = camb.one(v, yb[0], f0)
    tick(p, camb.one(v, yb[0] - 0.5, f0) - p, f"{v}", (-3.2, -5.6))
for v in (0.01, 0.1):
    p = camb.one(xb[1], yb[1], np.log10(v))
    tick(p, (1, -0.12), f"{v:g}", (4.6, -0.4), ha="left")
for y in (0, 5):
    a, b = camb.one(20, y, Z[y, -1]), camb.one(20, y, f0)
    seg(U, a, b, color="#000000", lw=0.65, ls=(0, (2.6, 1.6)), zorder=22 if y else 24)
    U.plot(*b, "o", ms=2.6, mfc=HI, mec="none", zorder=23 if y else 25)
    star(a)
along(camb, (1, yb[0], f0), (20, yb[0], f0), "Network evaluation", 15.5)
p = camb.one(xb[1], yb[1], np.log10(0.045))
U.text(p[0] + 21, p[1], "Power deviation", rotation=90, fontsize=6.8, ha="center", va="center", color=INK, zorder=62)


def callout(x, y, a, b, col, tip, start, ha="right"):
    for q, t, c in ((y, a, "#000000"), (y - 7.6, b, col)):
        U.text(x, q, t, fontsize=6.8, weight="bold", ha=ha, va="baseline", color=c, zorder=80)
    seg(U, start, tip, color="#000000", lw=0.9, zorder=69)


a = camb.one(20, 5, Z[5, -1])
callout(a[0] + 10.5, 136, "Largest growth", "(Diff-TS)", HI, a + (2.0, 2.6), (a[0] + 8.8, 129.4), ha="left")


def legend(x, y, w, rows, dy=7.6, xm=6.5, xt=13):
    """rounded pale key box with its upper left corner at (x, y); rows = [(draw, name, number)]"""
    h = dy * len(rows) + 4.2
    rbox(U, x, y - h, w, h, r=1.6, ec="#cfcfcf", lw=0.6, fc="#ffffff", zorder=75)
    for i, (draw, a, b) in enumerate(rows):
        yy = y - 2.3 - dy * (i + 0.5)
        draw(x + xm, yy)
        U.text(x + xt, yy - 2.1, a, fontsize=6.4, va="baseline", color=INK, zorder=77)
        if b:
            U.text(x + w - 3, yy - 2.1, b, fontsize=6.4, va="baseline", ha="right", color=INK, zorder=77)


def dot(c):
    return lambda x, y: U.plot(x, y, "o", ms=3.6, mfc=c, mec="none", zorder=77)


def dash(x, y):
    return seg(U, (x - 4.2, y), (x + 4.2, y), color=INK, lw=0.7, ls=(0, (2.4, 1.4)), zorder=77)


legend(
    0.5,
    143.5,
    57.2,
    [
        (dot(FULL), "Full-length", T["full"]["s"] + "×"),
        (dot(UNI), "UniPC", T["unipc"]["s"] + "×"),
        (dot(OURS), "FMC", T["fmc"]["s"] + "×"),
        (dash, "Training data", ""),
    ],
    dy=7.1,
    xm=5.9,
    xt=11.7,
)

# ---------------------------------------------------------------- (c) last clean prediction, flat panel in the colours of the two scales
fam = order[::-1]
ax = panel(fig, 374, 33.5, 110.5, 107, zorder=3)
ax.set_facecolor(PANE_R)
ax.set_xlim(-0.55, 5.55)
ax.set_ylim(-0.011, 0.315)
for q in ("top", "right"):
    ax.spines[q].set_visible(False)
ax.set_yticks([0, 0.1, 0.2, 0.3])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.tick_params(labelsize=6.3, labelcolor=INK, length=2, direction="inout", pad=1.6)
ax.set_xticks(range(6))
ax.grid(axis="y", color=GRID, lw=0.4)
ax.set_axisbelow(True)
TWO = dict(dts="Diff-\nTS", tfv="TF\n($v$)", pad="PaD-\nTS", tfx="TF\n($x_0$)", cnv="Conv", vdm="DDPM")
ax.set_xticklabels([TWO[f] for f in fam], fontsize=6.3, linespacing=0.95)
for i, f in enumerate(fam):
    a, u, c = (F[f][q]["v"] for q in ("forward", "unipc", "calibrated"))
    ax.plot([i, i], [c, u], color="#000000", lw=0.65, ls=(0, (2.6, 1.6)), zorder=3)
    ax.plot([i - 0.3, i + 0.3], [a, a], color="#000000", lw=1.3, zorder=4, solid_capstyle="butt")
    ax.plot(i, u, "o", ms=5, mfc=UNI, mec="none", zorder=5)
    ax.plot(i, c, "D", ms=3.9, mfc=OURS, mec="none", zorder=5)
ax.set_ylabel("Spectral error", fontsize=6.8, labelpad=1.5)


def dia(x, y):
    return U.plot(x, y, "D", ms=3.3, mfc=OURS, mec="none", zorder=77)


def bar(x, y):
    return seg(U, (x - 3, y), (x + 3, y), color="#000000", lw=1.3, zorder=77)


legend(435.2, 138.8, 47.5, [(dot(UNI), "UniPC", ""), (dia, "Calibrated", ""), (bar, "Forward", "")])
a = at(U, ax, 2, 0.137)
callout(482.5, 90, f"{rem[0][1]}–{rem[-1][1]}% removed", "(Calibrated)", OURS, a + (0.9, 0.2), (430.6, 91))
cap(84, [("(a) TransFusion ($x_0$) samples on Ford-256", "#000000")])
cap(253, [("(b) Drift along the", "#000000"), ("UniPC", UNI), ("path", "#000000")])
cap(426, [(r"(c) Final $\hat{x}_0$:", "#000000"), ("UniPC", UNI), ("and", "#000000"), ("Calibrated", OURS)])
save(fig, __file__)
