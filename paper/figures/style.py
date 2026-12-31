"""Shared drawing code of the result figures. All coordinates are points (1/72 inch) from the lower left corner."""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath, text_to_path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures" / "out"
DATA = json.loads((ROOT / "results" / "figures.json").read_text())
META = DATA["meta"]
FAMS, HIGH = META["fams"], META["high"]

# The paper uses Liberation Serif. Another Times-like font works too, with slightly different spacing.
FAMILY = next(
    (f for f in ("Liberation Serif", "Times New Roman", "Nimbus Roman", "STIXGeneral")
     if any(e.name == f for e in font_manager.fontManager.ttflist)), "DejaVu Serif")
plt.rcParams.update({
    "font.family": "serif", "font.serif": [FAMILY, "DejaVu Serif"], "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 7.2, "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2,
    "ytick.major.size": 2.2, "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.labelsize": 7.2, "axes.labelpad": 2, "lines.linewidth": 1.0, "lines.solid_capstyle": "butt",
    "hatch.linewidth": 0.5, "figure.dpi": 200})

# One colour per method in all figures
FULL, UNI, FMC, FMCP, REAL = "#939393", "#377eb8", "#d95f03", "#8c3d02", "#000000"
INK, MUTE, GRID = "#1a1a1a", "#5d5d5d", "#e3e3e3"
SHORT = dict(dts="Diff-TS", tfv="TF (<i>v</i>)", pad="PaD-TS", tfx="TF (<i>x</i><sub>0</sub>)", cnv="Conv", vdm="DDPM")
PLUS = "FMC<sup>+</sup>"
MIN_SCRIPT = 8.0


def mix(a, b, t):
    """Colour a moved towards b by t."""
    return to_hex([(1 - t) * x + t * y for x, y in zip(to_rgb(a), to_rgb(b))])


def light(c, t):
    return mix(c, "#ffffff", t)


def colormap(stops):
    return LinearSegmentedColormap.from_list("ramp", stops)


def save(fig, script):
    OUT.mkdir(exist_ok=True)
    name = Path(script).stem
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"paper/figures/out/{name}.pdf and .png")


def math_rise(s, size, weight="normal"):
    """Points by which matplotlib lifts a label with maths. Subtracting it keeps neighbouring labels on one baseline."""
    if "$" not in s:
        return 0.0
    from matplotlib.mathtext import MathTextParser
    font = FontProperties(family=FAMILY, size=size, weight=weight)
    return MathTextParser("path").parse(s, 72, font)[3][0][4]


# ------------------------------------------------------------------------------------------------ text with markup
_fonts = {}


def font(style="normal", weight="normal"):
    return _fonts.setdefault((style, weight), FontProperties(family=FAMILY, style=style, weight=weight))


def pieces(s, size, weight="normal"):
    """Split <i>, <b>, <sub> and <sup> markup into (string, size, vertical shift, style, weight)."""
    out, style, w, script = [], "normal", weight, 0
    for q in re.split(r"(</?(?:i|b|sub|sup)>)", s):
        if q in ("<i>", "</i>"):
            style = "italic" if q == "<i>" else "normal"
        elif q in ("<b>", "</b>"):
            w = "bold" if q == "<b>" else weight
        elif q in ("<sub>", "<sup>"):
            script = -1 if q == "<sub>" else 1
        elif q in ("</sub>", "</sup>"):
            script = 0
        elif q:
            shift = 0 if not script else (-0.20 * size if script < 0 else 0.33 * size)
            out.append((q, max(MIN_SCRIPT, 0.72 * size) if script else size, shift, style, w))
    return out


def advance(s, size, style="normal", weight="normal"):
    p = font(style, weight)
    p.set_size(100)
    return text_to_path.get_text_width_height_descent(s, p, False)[0] * size / 100


def width(s, size=8.2, weight="normal"):
    return sum(advance(q, z, style, w) for q, z, _, style, w in pieces(s, size, weight))


# ------------------------------------------------------------------------------------------------ canvas and axes
class Fig:
    """A page of W x H points with simple marks."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.fig = plt.figure(figsize=(W / 72, H / 72))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, W), ylim=(0, H))
        self.ax.axis("off")

    def text(self, x, y, s, size=8.2, c=INK, ha="l", weight="normal", rot=0, z=20, mid=False, bg=None, pad=0.8):
        """Text with its baseline at y, or the middle of its capitals with mid=True. bg fills the ground behind it."""
        q, m = -dict(l=0, c=0.5, r=1)[ha] * width(s, size, weight), -0.33 * size if mid else 0
        co, si, ink = np.cos(np.radians(rot)), np.sin(np.radians(rot)), []
        for t, zs, dy, style, w in pieces(s, size, weight):
            dy = dy if rot in (0, 90) else 1.5 * dy
            px, py = x + q * co - (m + dy) * si, y + q * si + (m + dy) * co
            self.ax.text(px, py, t, fontsize=zs, style=style, weight=w, color=c, rotation=rot, rotation_mode="anchor",
                         ha="left", va="baseline", family=FAMILY, zorder=z)
            if bg and t.strip():
                e = TextPath((0, 0), t, zs, font(style, w)).get_extents()
                ink.append((px + e.x0, py + e.y0, px + e.x1, py + e.y1))
            q += advance(t, zs, style, w)
        if bg:
            b = np.array(ink)
            x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
            self.rect(x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad, fc=bg, z=z - 0.5)

    def line(self, xs, ys, c=INK, lw=0.7, ls="-", z=5, cap="butt"):
        return self.ax.plot(xs, ys, color=c, lw=lw, ls=ls, zorder=z, solid_capstyle=cap, dash_capstyle=cap,
                            solid_joinstyle="round")[0]

    def rect(self, x, y, w, h, fc="none", ec="none", lw=0, z=4):
        return self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))

    def dot(self, x, y, r=2.4, fc=INK, ec="none", lw=0, z=8, ls="-"):
        return self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))

    def diamond(self, x, y, r=3, fc=FMCP, z=8):
        return self.poly([(x - r, y), (x, y + r), (x + r, y), (x, y - r)], fc=fc, z=z, joinstyle="miter")

    def poly(self, p, fc="none", ec="none", lw=0, z=4, **k):
        return self.ax.add_patch(Polygon(np.asarray(p), closed=True, fc=fc, ec=ec, lw=lw, zorder=z, **k))

    def arrow(self, x0, y0, x1, y1, c=INK, lw=0.9, head=3.2, wide=2.6, z=9):
        style = f"-|>,head_length={head},head_width={wide / 2}"
        return self.ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=1, lw=lw, color=c,
                                                 shrinkA=0, shrinkB=0, zorder=z, capstyle="butt", joinstyle="miter"))

    def frame(self, x, y, w, h, c=INK, lw=0.75, z=12):
        for a, b in (((x, x), (y, y + h)), ((x + w, x + w), (y, y + h)), ((x, x + w), (y, y)), ((x, x + w), (y + h, y + h))):
            self.line(a, b, c, lw, z=z, cap="projecting")

    def save(self, script):
        save(self.fig, script)


class Ax:
    """A data window on a page: x(v) and y(v) map data to points."""

    def __init__(self, F, x, y, w, h, xlim, ylim, logx=False, logy=False):
        self.F, self.x0, self.y0, self.w, self.h = F, x, y, w, h
        fx, fy = (np.log10 if log else (lambda v: np.asarray(v, float)) for log in (logx, logy))
        self.x = lambda v: x + w * (fx(v) - fx(xlim[0])) / (fx(xlim[1]) - fx(xlim[0]))
        self.y = lambda v: y + h * (fy(v) - fy(ylim[0])) / (fy(ylim[1]) - fy(ylim[0]))

    def grid(self, xs=(), ys=(), c=GRID, lw=0.5, z=1):
        for v in xs:
            self.F.line([self.x(v)] * 2, [self.y0, self.y0 + self.h], c, lw, z=z)
        for v in ys:
            self.F.line([self.x0, self.x0 + self.w], [self.y(v)] * 2, c, lw, z=z)

    def xticks(self, values, size=8, length=2.2, gap=2.4):
        for v in values:
            self.F.line([self.x(v)] * 2, [self.y0, self.y0 - length], INK, 0.6, z=12)
            self.F.text(self.x(v), self.y0 - length - gap - 0.67 * size + 0.2, f"{v:g}", size, ha="c")

    def yticks(self, values, size=8, length=2.2, gap=2):
        for v in values:
            self.F.line([self.x0, self.x0 - length], [self.y(v)] * 2, INK, 0.6, z=12)
            self.F.text(self.x0 - length - gap, self.y(v), f"{v:g}", size, ha="r", mid=True)
