"""Figure 6. Comparison with six training-free corrections from image diffusion."""

from style import *

D = DATA["f06"]
ROWS, KEYS = D["rows"], D["order"]
ALL, HI = ({k: ROWS[k][g]["v"] for k in KEYS} for g in ("all", "high"))
S_ALL, S_HI = ({k: ROWS[k][g]["s"] for k in KEYS} for g in ("all", "high"))
ORACLE = {k: ROWS[k]["oracle"]["v"] for k in KEYS if ROWS[k]["oracle"]}
NAME = dict(
    {k: ROWS[k]["name"] for k in KEYS},
    plus="FMC$^{\\mathbf{+}{\\dagger}}$",
    scg="Spectral correction",
    spa="Spectral alignment",
)
OURS = ("plus", "fmc")
INK_, GRID_, EDGE, OURS_COL, PLUS_COL = "#1a1a1a", "#d9d9d9", "#2f3f8f", "#6d7ba7", "#5e5481"
SEQ = colormap(["#daefe7", "#c8e7dc", "#b2d6d6", "#9bb9cc", "#8e99ba", "#6d7ba7", "#827a9d", "#5e5481"])
W, HT = 234.0, 200.88  # page in points, one data unit = one point
fig = plt.figure(figsize=(W / 72, HT / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, HT)
ax.axis("off")

# projection: x = method (worst to best, best nearest to the reader), y = row (0 high-bias families, 1 all settings), z = ratio
O, U, V, H = np.array([29.5, 74.6]), np.array([19.5, -3.1]), np.array([12.5, 17.0]), 89.9
NX, NY = 8, 2


def pr(x, y, z=0.0):
    return O + x * U + y * V + np.array([0, z * H])


line = lambda a, b, **k: ax.plot([a[0], b[0]], [a[1], b[1]], solid_capstyle=k.pop("cap", "butt"), **k)
tilt, deep = (np.degrees(np.arctan2(v[1], v[0])) for v in (U, V))  # page angle of the method axis and of the depth axis
order = KEYS[::-1]
INK = "#4d4d4d"
frame, grid = dict(color=INK, lw=0.6, zorder=1), dict(color=GRID_, lw=0.4, zorder=0)

# box: floor, left wall, back wall
for i in range(NX):
    line(pr(i + 0.5, 0), pr(i + 0.5, NY), **grid)
    line(pr(i + 0.5, NY), pr(i + 0.5, NY, 1), **grid)
for j in range(NY):
    line(pr(0, j + 0.5), pr(NX, j + 0.5), **grid)
    line(pr(0, j + 0.5), pr(0, j + 0.5, 1), **grid)
for z in (0.25, 0.5, 0.75):
    line(pr(0, 0, z), pr(0, NY, z), **grid)
    line(pr(0, NY, z), pr(NX, NY, z), **grid)
for a, b in [
    ((0, 0, 0), (NX, 0, 0)),
    ((NX, 0, 0), (NX, NY, 0)),
    ((0, 0, 0), (0, NY, 0)),
    ((0, NY, 0), (NX, NY, 0)),
    ((0, 0, 0), (0, 0, 1)),
    ((0, NY, 0), (0, NY, 1)),
    ((NX, NY, 0), (NX, NY, 1)),
]:
    line(pr(*a), pr(*b), **frame)
ax.plot(
    *zip(pr(0, 0, 1), pr(0, NY, 1), pr(NX, NY, 1)), color=INK_, lw=1.0, zorder=1.2, ls=(0, (4, 2))
)  # the box ends at UniPC = 1
p = pr(NX - 0.1, NY, 1)
ax.text(
    p[0],
    p[1] + 2.6,
    "UniPC (20 NFE)",
    rotation=tilt,
    rotation_mode="anchor",
    ha="right",
    va="bottom",
    fontsize=8,
    color=INK_,
)

# bars, back row first, left to right
w, d = 0.70, 0.54
col = {k: to_hex(SEQ(0.5 * i / 5)) for i, k in enumerate(order[:6])}
col.update(fmc=OURS_COL, plus=PLUS_COL)
for j, val, s in ((1, ALL, S_ALL), (0, HI, S_HI)):
    for i, k in enumerate(order):
        x0, x1, y0, y1, h, c, z, own = (
            i + 0.5 - w / 2,
            i + 0.5 + w / 2,
            j + 0.5 - d / 2,
            j + 0.5 + d / 2,
            val[k],
            col[k],
            3 + 10 * (1 - j) + i * 0.5,
            k in OURS,
        )
        front, side, top = [
            mix(c, *t)
            for t in (
                (("#ffffff", 0.06), ("#000000", 0.10), ("#000000", 0.24))
                if own
                else (("#ffffff", 0.30), ("#ffffff", 0.08), ("#000000", 0.08))
            )
        ]

        def face(p, f):
            return ax.add_patch(
                Polygon([pr(*q) for q in p], closed=True, fc=f, ec=EDGE, lw=0.5, joinstyle="round", zorder=z)
            )

        face([(x0, y0, 0), (x1, y0, 0), (x1, y0, h), (x0, y0, h)], front)
        face([(x1, y0, 0), (x1, y1, 0), (x1, y1, h), (x1, y0, h)], side)
        face([(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)], top)
        if j == 1 and k in ORACLE:
            o = ORACLE[k]
            ax.plot(
                *zip(pr(x0 - 0.07, y0, o), pr(x1 + 0.07, y0, o)),
                color="#000000",
                lw=1.1,
                zorder=z + 0.1,
                solid_capstyle="butt",
            )
        p = pr(i + 0.5, y0, min(h, ORACLE.get(k, h)) if j else h)
        ax.text(
            p[0] + 0.45,
            p[1] - (2.5 if j else 2.1),
            s[k],
            ha="center",
            va="top",
            fontsize=7,
            fontweight="bold" if own else "normal",
            color="#ffffff" if own else INK_,
            zorder=z + 0.2,
            rotation=tilt,
            rotation_mode="anchor",
        )

# axes: heights, methods, rows
for z in (0, 0.25, 0.5, 0.75, 1):
    p = pr(0, 0, z)
    line(p, p + (1.8, 0), color=INK, lw=0.5, zorder=1)
    ax.text(p[0] - 2.5, p[1], f"{z:g}", ha="right", va="center", fontsize=8, color=INK_)
ax.text(
    1.5,
    pr(0, 0, 0.55)[1],
    "C-FID relative to UniPC",
    rotation=90,
    ha="left",
    va="center",
    fontsize=8,
    style="italic",
    color=INK_,
)
for i, k in enumerate(order):
    p = pr(i + 0.5, 0)
    own = k in OURS
    line(p, pr(i + 0.5, 0.12), color=INK, lw=0.5, zorder=1)
    ax.text(
        p[0] + 2.2,
        p[1] - 2.6,
        NAME[k],
        rotation=50,
        rotation_mode="anchor",
        ha="right",
        va="top",
        fontsize=8,
        fontweight="bold" if own else "normal",
        color=mix(col[k], "#000000", 0.22) if own else INK_,
    )
for j, s in ((0, "High-bias\nfamilies"), (1, "All\nsettings")):
    p = pr(NX, j + 0.5)
    line(p, pr(NX - 0.07, j + 0.5), color=INK, lw=0.5, zorder=1)
    ax.text(
        p[0] + (5.4 if j == 0 else 3.5), p[1] - 1.5, s, ha="left", va="center", fontsize=8, linespacing=0.92, color=INK_
    )
x, y = W - 25.5, HT - 6
line((x - 13, y), (x - 3, y), color="#000000", lw=1.0)
ax.text(x, y, "Oracle", ha="left", va="center", fontsize=8, color=INK_)
save(fig, __file__)
