"""Figure 8. Results on the data sets of the PaD-TS and TransFusion papers."""

from style import *

R = DATA["f08"]["rows"]
W, H = 486, 158.4
F = Fig(W, H)
DASH = (0, (2.5, 1.3))


def diam(n):
    return (24 + 0.056 * n) ** 0.5


NAME = ["Stocks", "Energy", "Sines", "MuJoCo", "Air quality"]
L, GAPS, RR, Y0, YT = 29.5, (27.5, 37.5, 32.5), 3.0, 23.5, 125.5
PW = (W - L - RR - sum(GAPS)) / 4
ORDER = NAME
PAN = [
    ("(a) PaD-TS (<i>x</i><sub>0</sub>)", "cfid", "PaD", (0.73, 430), (1, 10, 100), "C-FID relative to real data"),
    ("(b) TransFusion (<i>v</i>)", "cfid", "Trans", (0.88, 17.2), (1, 2, 5, 10), "C-FID relative to real data"),
    ("(c) PaD-TS (<i>x</i><sub>0</sub>)", "paper", "PaD", (2.8e-4, 0.125), (0.001, 0.01, 0.1), "VDS"),
    (
        "(d) TransFusion (<i>v</i>)",
        "paper",
        "Trans",
        (0.0178, 0.68),
        (0.02, 0.05, 0.1, 0.2, 0.5),
        "Discriminative score",
    ),
]


def arrow(F, x, y0, y1, tip, q=1.2, head=2.5, half=1.4, c="#8c8c8c"):
    """down from the public sampler, round the corner, into a head of its own"""
    q = min(q, abs(y0 - y1))
    F.ax.add_patch(
        PathPatch(
            MPath(
                [(x, y0), (x, y1 + q), (x, y1), (x - q, y1), (tip + head - 0.2, y1)],
                [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO],
            ),
            fc="none",
            ec=c,
            lw=0.9,
            zorder=6,
            capstyle="butt",
            joinstyle="round",
        )
    )
    F.poly([(tip, y1), (tip + head, y1 + half), (tip + head, y1 - half)], fc=c, z=6)


for i, (ti, m, mod, yl, tk, yn) in enumerate(PAN):
    x0 = L + i * PW + sum(GAPS[:i])
    a = Ax(F, x0, Y0, PW, YT - Y0, (0, 4), yl, logy=True)
    a.yticks(tk)
    a.grid(ys=[t for t in tk if not (m == "cfid" and t == 1)], c="#dedede")
    pit = (PW - 1.2) / 4
    F.text(x0 + PW / 2, YT + 4.6, ti, 8.8, ha="c")
    F.text(
        x0 - (24.6 if i == 0 else 20.4 if i == 1 else 31.0 if i == 2 else 26.6) + 1,
        (Y0 + YT) / 2,
        yn,
        8.2,
        rot=90,
        ha="c",
        mid=True,
    )
    if m == "cfid":
        F.line([x0, x0 + PW], [a.y(1)] * 2, REAL, 0.9, (0, (3.2, 2)), z=3)
    rows = sorted([r for r in R if r["model"].startswith(mod)], key=lambda r: ORDER.index(r["name"]))
    for j, r in enumerate(rows):
        g = (lambda s: r["cfid_rel"][s]) if m == "cfid" else (lambda s: r["paper"][s]["v"])
        yp, yu, yf, yb = (a.y(g(s)) for s in ("public", "unipc", "fmc", "plus"))
        xc = x0 + 0.6 + pit * (j + 0.5)
        d0 = diam(r["nfe_public"])
        near = yu - min(yf, yb) < 5.2
        xs, df, db, dr = (xc - 3.7, 4.95, 5.6, 10.45) if near else (xc - 4.95, 3.3, 3.6, 10.55)
        xr = xs + dr  # close values stand side by side without a stem or an arrow
        if j % 2 == 0:
            F.rect(
                x0 + (pit * j + 0.6 if j else 0), Y0, pit + (0 if j else 0.6), YT - Y0, fc="#f0f0f0", z=0.3
            )  # one ground per data set
        if not near:
            F.line([xs, xs], [yu - 2.5, min(yf, yb)], UNI, 0.8, (0, (2.2, 1.4)), z=5)
        F.dot(xs, yu, 1.95, fc="white", ec=UNI, lw=1.1, z=8)
        F.dot(xs - df, yf, 2.2, fc=FMC, z=9)
        F.diamond(xs + db, yb, 2.85, fc=FMCP, z=9)
        F.dot(xr, yp, d0 / 2 - 0.4, fc="white", ec=FULL, lw=1.2, ls=DASH, z=7)
        y0 = yp - d0 / 2 - 0.4
        if not near:
            arrow(F, xr, y0, yb, xs + db + 3.35)
        s = r["name"] + ("*" if r["independent_test"] else "")
        xn = min(
            x0 + pit * (j + 0.5) + (1.8 if r["independent_test"] else 0), min(x0 + PW + 6, W - 1) - width(s, 8) / 2
        )  # names on two heights, each centred on its column
        F.text(xn, Y0 - 9.0 - 9.0 * (j % 2), s, 8, ha="c")
    F.frame(x0, Y0, PW, YT - Y0, lw=0.9)
y = H - 8.6
x = 32  # key
for mk, s, dx in (
    ("p", "Public sampler", 71),
    ("u", "UniPC", 41),
    ("f", "FMC", 36),
    ("b", PLUS, 40),
    ("r", "Real data", 0),
):
    if mk == "p":
        F.dot(x, y, 4.0, fc="white", ec=FULL, lw=1.2, ls=DASH)
    if mk == "u":
        F.dot(x, y, 1.95, fc="white", ec=UNI, lw=1.1)
    if mk == "f":
        F.dot(x, y, 2.2, fc=FMC)
    if mk == "b":
        F.diamond(x, y, 2.85, fc=FMCP)
    if mk == "r":
        F.line([x - 3, x + 10], [y, y], REAL, 0.9, (0, (3.2, 2)))
    F.text(x + (13 if mk == "r" else 7.2 if mk == "p" else 5.4), y, s, 8.4, mid=True)
    x += dx
bx = 300
F.rect(bx, y - 7.0, 183, 14.0, ec="#b5b5b5", lw=0.6)
F.text(bx + 7, y, "NFE", 8.4, mid=True)
for n, x in ((20, bx + 40), (250, bx + 71), (500, bx + 110), (1000, bx + 151.5)):
    F.dot(x, y, diam(n) / 2, fc="#cfcfcf")
    F.text(x + diam(n) / 2 + 2.4, y, str(n), 8.4, mid=True)
F.save(__file__)
