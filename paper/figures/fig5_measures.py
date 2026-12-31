"""Figure 5. Further measures on the benchmark. Lower is better."""

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style import *

D = DATA["f05"]


def v(k, f, s):
    return D["mean"][k][f][s]["v"]


def drop(k, f):
    return 100 * (1 - v(k, f, "fmc") / v(k, f, "unipc"))


def page(w_in, h_pt):
    fig = plt.figure(figsize=(w_in, h_pt / 72))
    fig.wpt, fig.hpt = 72 * w_in, h_pt
    return fig


def axpt(fig, x, y, w, h, **kw):
    """axes with the lower left corner at (x, y) and size (w, h), all in points"""
    return fig.add_axes([x / fig.wpt, y / fig.hpt, w / fig.wpt, h / fig.hpt], **kw)


def textpt(fig, x, y, s, **kw):
    return fig.text(x / fig.wpt, y / fig.hpt, s, **kw)


def linept(fig, x0, y0, x1, y1, **kw):
    l = Line2D([x0 / fig.wpt, x1 / fig.wpt], [y0 / fig.hpt, y1 / fig.hpt], transform=fig.transFigure, **kw)
    fig.lines.append(l)
    return l


def darrow(ax, x, y0, y1, color="#000000", lw=0.9, head=4.2, zorder=5):
    a = FancyArrowPatch(
        (x, y0),
        (x, y1),
        arrowstyle=f"-|>,head_length={head * .75},head_width={head * .38}",
        mutation_scale=1,
        lw=lw,
        color=color,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
        joinstyle="miter",
    )
    ax.add_patch(a)
    return a


BLUE = mix(
    UNI, "#ffffff", 0.24
)  # a little lighter than the reference so that blue and orange also differ in grey print

H, Y0, AH, W, GAP = 107, 21, 58, 62.4, 3.2  # points
fig = page(6.75, H)
FAM = META["high"] + META["low"]
BW, CAP = 5.6, 3.1
X = np.array(
    [8.8, 19.7, 30.6, 41.5, 49.75, 57.9]
)  # bar centres in points: the four high-bias bars stand wider for their labels
TOP = dict(disc_large=0.272, disc_std=0.140, pred=None, w1=0.0252, acf=0.0288, ccf=0.0735)
TICK = dict(
    disc_large=((0, 0.1, 0.2), "%.1f"),
    disc_std=((0, 0.05, 0.10), "%.2f"),
    pred=((0, 0.068, 0.069, 0.070), "%.3f"),
    w1=((0, 0.01, 0.02), "%.2f"),
    acf=((0, 0.01, 0.02), "%.2f"),
    ccf=((0, 0.02, 0.04, 0.06), "%.2f"),
)
LIFT = {
    ("disc_large", "tfv"): 0.8,
    ("disc_std", "dts"): 1.8,
    ("disc_std", "tfv"): -0.3,
    ("disc_std", "tfx"): 2.6,
    ("ccf", "pad"): 4.0,
}  # points added so that neighbouring labels stay apart
SHIFT = {}
BR = (4.6, 7.4)
LO, HI = 0.0674, 0.07105  # Predictive: axis break at 4.6 to 7.4 pt, linear from LO to HI above it


def ypt(k, y):
    if k != "pred":
        return y / TOP[k] * AH
    return 0 if y == 0 else BR[1] + (y - LO) / (HI - LO) * (AH - BR[1])


def label(ax, x, y, s):
    w = 3 * len(s[:-1]) + 6
    a = x - (w + 2.0) / 2  # digits are 3 pt wide, the per cent sign 6 pt, then a small drawn arrow
    ax.add_patch(
        Rectangle((a - 0.2, y - 1.0), w + 2.6, 5.9, fc="white", ec="none", lw=0, zorder=1)
    )  # hides the grid behind the label
    ax.text(a, y, s, ha="left", va="baseline", fontsize=6, weight="bold", zorder=6)
    ax.add_patch(
        FancyArrowPatch(
            (a + w + 1.0, y + 4.3),
            (a + w + 1.0, y - 0.4),
            arrowstyle="->,head_length=1.3,head_width=.9",
            mutation_scale=1,
            lw=0.65,
            color=INK,
            shrinkA=0,
            shrinkB=0,
            zorder=6,
            clip_on=False,
        )
    )


def icon(x, y, k, s=9.6):
    """line pictogram of the measure in a box of s points: classifier (more or fewer units), forecast, two distributions, decaying stems, two shifted waves"""
    a = axpt(fig, x, y, s, s)
    a.set(xlim=(0, 10), ylim=(0, 10))
    a.axis("off")
    I, G = INK, mix(INK, "#ffffff", 0.55)
    t = np.linspace(0.4, 9.6, 80)
    if k in ("disc_large", "disc_std"):
        C = (
            [(1.2, (2.2, 5, 7.8)), (5, (0.9, 3.63, 6.37, 9.1)), (8.8, (3.4, 6.6))]
            if k == "disc_large"
            else [(1.6, (3.1, 6.9)), (5, (3.1, 6.9)), (8.4, (5,))]
        )
        for (xa, ya), (xb, yb) in zip(C, C[1:]):
            for p in ya:
                for q in yb:
                    a.plot([xa, xb], [p, q], color=G, lw=0.3, zorder=1)
        for xa, ya in C:
            for p in ya:
                a.add_patch(Circle((xa, p), 0.95, fc="white", ec=I, lw=0.5, zorder=2, clip_on=False))
    elif k == "pred":
        a.plot([0.4, 2.2, 3.7, 5.3], [3.2, 6.6, 3.0, 6.2], color=I, lw=0.8)
        a.plot([5.3, 7.0, 8.6], [6.2, 3.8, 7.6], color=I, lw=0.8, ls=(0, (1.3, 1.1)))
        a.add_patch(Polygon([(9.6, 9.6), (7.4, 7.7), (9.5, 6.9)], fc=I, ec="none"))
    elif k == "w1":

        def g(m, w):
            return 7.6 * np.exp(-0.5 * ((t - m) / w) ** 2) + 1.2

        a.fill_between(t, 1.2, g(6.3, 1.5), color=mix(INK, "#ffffff", 0.75), lw=0)
        a.plot(t, g(6.3, 1.5), color=G, lw=0.6)
        a.plot(t, g(3.7, 1.5), color=I, lw=0.8)
        a.plot([0.2, 9.8], [1.2, 1.2], color=I, lw=0.5)
    elif k == "acf":
        for p, q in zip(np.linspace(1, 9, 6), (8.6, 6.4, 4.7, 3.5, 2.7, 2.2)):
            a.plot([p, p], [1.2, q], color=I, lw=0.6)
            a.add_patch(Circle((p, q), 0.72, fc=I, ec="none", clip_on=False))
        a.plot([0.2, 9.8], [1.2, 1.2], color=I, lw=0.5)
    else:
        a.plot(t, 5 + 3.4 * np.sin(1.35 * (t - 0.4)), color=I, lw=0.8)
        a.plot(t, 5 + 3.4 * np.sin(1.35 * (t - 1.7)), color=G, lw=0.8)


r = fig.canvas.get_renderer()
xs, x0 = [], 1.0
for i, k in enumerate(D["order"]):
    tk, fm = TICK[k]
    lab = ["0" if t == 0 else fm % t for t in tk]
    x0 += {3: 3.0}.get(i, 0) + (15 if k != "disc_large" else 12) + (3 if k == "pred" else 0)
    ax = axpt(fig, x0, Y0, W, AH)
    ax.set(xlim=(0, W), ylim=(0, AH))
    xs.append(x0)
    ax.set_yticks([ypt(k, t) for t in tk])
    ax.set_yticklabels(lab, fontsize=6.2)
    ax.set_xticks(X)
    ax.set_xticklabels(
        [
            META["short"][f].replace("$v$", r"$\mathbfit{v}$").replace("$x_0$", r"$\mathbfit{x}_{\mathbf{0}}$")
            for f in FAM
        ],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=6,
        weight="bold",
    )
    ax.tick_params(axis="x", length=0, pad=1.6)
    ax.tick_params(axis="y", length=1.8, width=0.5, pad=1.5)
    ax.grid(axis="x", color="#d9d9d9", lw=0.5)
    ax.grid(axis="y", color=mix("#d9d9d9", "#ffffff", 0.5), lw=0.4)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set(linewidth=0.7, color=INK)
    tops = []
    for x, f in zip(X, FAM):
        t, u, c = (ypt(k, v(k, f, s)) for s in ("T", "unipc", "fmc"))
        ax.add_patch(Rectangle((x - BW / 2, 0), BW, c, fc=FMC, ec=INK, lw=0.5, zorder=3))
        if u > c:
            ax.add_patch(Rectangle((x - BW / 2, c), BW, u - c, fc=BLUE, ec=INK, lw=0.5, zorder=3))
        ax.add_patch(
            Rectangle((x - CAP, t - 0.75), 2 * CAP, 1.5, fc=mix("#9bbfdc", "#ffffff", 0.35), ec=INK, lw=0.4, zorder=4)
        )
        y1 = (min(u, t - 0.75) if t > u - 4 else u) - 0.5
        if f in META["high"] and y1 - c > 4.6:
            darrow(
                ax, x, y1, c + 0.3, lw=0.75, head=3.2, zorder=5
            )  # only with a number above and only where shaft and head both show
        if f in META["high"]:
            tops.append((x, f, max(t + 0.75, u)))
    for j, (x, f, y) in enumerate(tops):  # a label next to a taller bar moves .4 pt away from it
        y0 = y + 1.6 + LIFT.get((k, f), 0)

        def near(q):
            return 0 <= q <= 3 and tops[q][2] > y0 - 1.2

        dx = SHIFT.get((k, f), 0.55 * (int(near(j - 1)) - int(near(j + 1))))
        label(ax, x + dx, y0, f"{drop(k, f):.0f}%")
    if k == "pred":
        z = np.linspace(-2, W + 2, 41)
        w = 0.7 * np.where(np.arange(41) % 2, 1, -1)
        ax.add_patch(
            Polygon(
                np.r_[np.c_[z, BR[0] + 0.7 + w], np.c_[z, BR[1] - 0.7 + w][::-1]],
                fc="white",
                ec="none",
                zorder=7,
                clip_on=False,
            )
        )
        for b in (BR[0] + 0.7, BR[1] - 0.7):
            ax.plot(z, b + w, color=INK, lw=0.4, zorder=8, clip_on=False)
    T = textpt(
        fig,
        x0 + W / 2 + 5.8,
        Y0 + AH + 3.8 - math_rise(D["title"][k], 7.5),
        D["title"][k],
        ha="center",
        va="baseline",
        fontsize=7.5,
    )
    tw = T.get_window_extent(r).width * 72 / fig.dpi
    icon(x0 + W / 2 + 5.8 - tw / 2 - 12.2, Y0 + AH + 1.6, k)
    x0 += W + GAP
for a, b, t in ((0, 2, "Learned scores"), (3, 5, "Distribution and correlation errors")):
    linept(fig, xs[a], H - 14, xs[b] + W, H - 14, color=INK, lw=0.5)
    textpt(fig, (xs[a] + xs[b] + W) / 2, H - 8.3, t, ha="center", va="baseline", fontsize=7.6)
h = [
    Patch(fc=BLUE, ec=INK, lw=0.5, label="UniPC"),
    Patch(fc=FMC, ec=INK, lw=0.5, label="FMC"),
    Patch(fc=mix("#9bbfdc", "#ffffff", 0.35), ec=INK, lw=0.4, label="Full-length"),
]


class Cap:  # legend picture of the flat Full-length cap
    def legend_artist(self, legend, handle, fs, box):
        b = Rectangle(
            (box.xdescent, box.height / 2 - 0.75),
            box.width,
            1.5,
            fc=mix("#9bbfdc", "#ffffff", 0.35),
            ec=INK,
            lw=0.4,
            transform=box.get_transform(),
        )
        box.add_artist(b)
        return b


L = fig.legend(
    handles=h,
    handler_map={h[2]: Cap()},
    loc="upper center",
    bbox_to_anchor=(0.5, 1 - 1.55 / H),
    borderaxespad=0,
    ncol=3,
    frameon=True,
    fancybox=False,
    fontsize=6.8,
    handlelength=1.4,
    handleheight=0.62,
    columnspacing=1.1,
    handletextpad=0.45,
    borderpad=0.28,
)
L.get_frame().set(edgecolor="none", linewidth=0, facecolor="none", alpha=0)
fig.canvas.draw()
q = L.get_frame().get_window_extent(r)
k = 72 / fig.dpi  # frame drawn by hand, so that the row sits in its middle
fig.add_artist(
    Rectangle(
        (q.x0 * k / (6.75 * 72), (q.y0 * k + 0.75) / H),
        q.width * k / (6.75 * 72),
        q.height * k / H,
        transform=fig.transFigure,
        fc="none",
        ec=mix(INK, "#ffffff", 0.5),
        lw=0.6,
    )
)
save(fig, __file__)
