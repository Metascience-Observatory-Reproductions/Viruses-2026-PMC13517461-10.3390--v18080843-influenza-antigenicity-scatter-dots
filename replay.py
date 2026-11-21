"""Regenerate the plotted dots of Figures 4, 7 and 11 of Agarwal, Yogarayan & Sayeed, "FluEvoFormer: A
Structure-Guided Generative Foundation Model for Prospective Influenza Antigenic Evolution and Vaccine
Strain Selection", Viruses 18(8), 843 (2026), https://doi.org/10.3390/v18080843, from MATLAB's
Mersenne-Twister stream seeded with 42 (rng(42); randn / rand).

The published values are the positions of the plotted dots, read from the vector graphics of the article
PDF by extract_figure_points.py and converted to axis units (CSV next to this script).  Each figure is
one program that starts with rng(42):

  Figure 4   obs  = -2.1 + sd*randn,  pred = c0 + c1*obs + c2*randn   (900 A/H1N1 then 950 A/H3N2 dots),
             obs and pred then held to [-4.8, 0.15] and [-4.9, 0.25]
  Figure 7   left and middle panels: four clusters of "Taxa" (3 x randn, 1 x rand) and of "Pseudo-time"
             (3 x randn, 1 x rand), values of Taxa outside [0, 1650] dropped; right panel: three groups,
             an x (Date) and a y block of randn each
  Figure 11  4962 randn draws are not used by a plotted dot, then for four cluster centres and three
             groups (historical observed, generated future-like, observed future) an x and a y block

A dot position in a PDF has no printed digits: coordinates are stored to about 0.001 pt, and tick marks
are unevenly spaced by up to 0.01 pt.  The comparison therefore uses TOL_PT = 0.01 pt, converted to axis
units with each axis's scale (TOL below), instead of a printed rounding step.  Constants are rounded to the
fewest decimals that keep every dot within the tolerance (the coefficients of the Figure 4 predictions are
fitted, see README).

MATLAB's randn has no public specification, so it is rebuilt below on the raw 32-bit outputs of the
Mersenne Twister (NumPy's legacy RandomState supplies those): per draw two 32-bit words, a 256-layer
ziggurat with 53-bit mantissas; rand takes two words per double.  `octave replay.m` does the same in
MATLAB / GNU Octave.

Run:  python replay.py     (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Viruses-2026-PMC13517461-10.3390--v18080843-influenza-antigenicity-scatter-dots.csv"
SEED = 42
TOL_PT = 0.01
# 0.01 pt in axis units: (figure, panel kind) -> (x tolerance, y tolerance)
TOL = {"Figure 4": (0.01 / 20.386, 0.01 / 20.386),
       "Figure 7": (0.01 / 4765.8, 0.01 / 0.073605),         # pseudo-time, taxa
       "Figure 7 right": (0.01 / 15.398, 0.01 / 121.448 * 0.95),   # year, density
       "Figure 11": (0.01 / 23.8135, 0.01 / 23.8135)}

# ---------------------------------------------------------------- MATLAB's rng(42), randn and rand -------
R_TAIL = 3.6541528853610088        # start of the tail of the 256-layer ziggurat (Marsaglia & Tsang)


def _tables():
    M = 2.0 ** 52
    v = R_TAIL * math.exp(-R_TAIL ** 2 / 2) + math.sqrt(math.pi / 2) * math.erfc(R_TAIL / math.sqrt(2))
    w, k, f = [0.0] * 256, [0.0] * 256, [0.0] * 256
    x1 = R_TAIL
    w[255], f[255] = x1 / M, math.exp(-0.5 * x1 * x1)
    k[0], w[0], f[0] = int(x1 * f[255] / v * M), v / f[255] / M, 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2 * math.log(v / x1 + f[i + 1]))
        k[i + 1], w[i], f[i] = int(x / x1 * M), x / M, math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0.0
    return w, k, f


class Stream:
    """rng(seed) of MATLAB: one stream of 32-bit words; randn and rand take words in program order."""

    def __init__(self, seed=None, nwords=40000):
        seed = SEED if seed is None else seed
        self.words = [int(x) for x in np.random.RandomState(seed).randint(0, 2 ** 32, size=nwords, dtype=np.uint32)]
        self.pos = 0
        self.tab = _tables()

    def _next(self):
        self.pos += 1
        return self.words[self.pos - 1]

    def _u53(self):
        a, b = self._next() >> 5, self._next() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    def rand(self, n):
        return np.array([self._u53() for _ in range(n)])

    def _randn1(self):
        w, k, f = self.tab
        while True:
            a, b = self._next(), self._next()
            layer = ((b >> 24) + 1) & 255
            q = (((a >> 3) << 24) | (b & 0xFFFFFF)) - 2 ** 52
            x = q * w[layer]
            if abs(q) < k[layer]:
                return x
            if layer == 0:                                   # tail
                while True:
                    xx, yy = -math.log(self._u53()) / R_TAIL, -math.log(self._u53())
                    if yy + yy >= xx * xx:
                        break
                return (R_TAIL + xx) if q > 0 else -(R_TAIL + xx)
            if f[layer] + self._u53() * (f[layer - 1] - f[layer]) < math.exp(-0.5 * x * x):
                return x

    def randn(self, n):
        return np.array([self._randn1() for _ in range(n)])

    def skip_words(self, n):
        self.pos += n


# ---------------------------------------------------------------- the three programs -------------------------
def figure4():
    """Observed (x) and predicted (y) HI-derived antigenicity, panels A/H1N1 and A/H3N2."""
    s = Stream()
    out = []
    for panel, group, n, sd, c in (("left panel (A/H1N1)", "A/H1N1", 900, 0.9098, (-0.4677, 0.7844, 0.5622)),
                                   ("middle panel (A/H3N2)", "A/H3N2", 950, 0.9478, (-0.4736, 0.7738, 0.6230))):
        z1 = s.randn(n)
        z2 = s.randn(n)
        obs = -2.1 + sd * z1
        pred = c[0] + c[1] * obs + c[2] * z2             # predicted from the unclipped observed value
        x, y = np.clip(obs, -4.8, 0.15), np.clip(pred, -4.9, 0.25)
        out.append(("Figure 4", panel, group, x, y, np.arange(n), np.arange(n), "Figure 4"))
    return out


def figure7():
    """Taxa (y) and Pseudo-time (x) of the left and middle panels; Date (x) and density (y) of the right panel."""
    s = Stream()
    taxa = np.concatenate([430 + 180 * s.randn(360), 850 + 210 * s.randn(430), 1280 + 190 * s.randn(390),
                           600 + 430 * s.rand(180)])
    ptime = np.concatenate([0.0148 + 0.001 * s.randn(360), 0.0152 + 0.0011 * s.randn(430),
                            0.0154 + 0.0012 * s.randn(390), 0.012 + 0.0038 * s.rand(180)])
    keep = (taxa >= 0) & (taxa <= 1650)                   # 1341 of 1360 draws stay
    idx = np.flatnonzero(keep)
    out = []
    for panel in ("left panel (historical recommended strain)", "middle panel (FluEvoFormer-ranked strain)"):
        out.append(("Figure 7", panel, "dots", ptime[keep], taxa[keep], idx, idx, "Figure 7"))
    s.skip_words(15958 - s.pos)                           # 10,402 words feed nothing that was matched
    right = []
    for group, n, (ax, bx), (ay, by) in (("orange", 90, (2019.5, 0.18), (0.72, 0.075)),
                                         ("yellow", 120, (2019.8, 0.22), (0.40, 0.07)),
                                         ("red", 70, (2019.7, 0.20), (0.12, 0.045))):
        x = ax + bx * s.randn(n)
        y = (ay + by * s.randn(n)) / 0.95                 # density on a 0-0.95 axis -> fraction of panel height
        out.append(("Figure 7", "right panel (clade-level context)", group, x, y, np.arange(n), np.arange(n),
                    "Figure 7 right"))
    return out


def figure11():
    """Embedding-space scatter: four cluster centres, three groups, an x and a y block each."""
    s = Stream()
    s.randn(4962)                                         # not used by a plotted dot
    centres = [(-2.0, 0.5), (-0.7, 1.6), (0.8, 0.2), (1.8, 1.4)]
    groups = [("historical-observed", 105, 0.0, 0.0, 0.36),      # name, n, x shift, y shift, sd
              ("generated-future-like", 65, 0.32, 0.06, 0.39),
              ("observed-future", 45, 0.47, 0.10, 0.33)]
    acc = {g[0]: ([], [], [], []) for g in groups}
    for cx, cy in centres:
        for name, n, dx, dy, sd in groups:
            x = cx + dx + sd * s.randn(n)
            y = cy + dy + sd * s.randn(n)
            a = acc[name]
            a[0].append(x); a[1].append(y)
    out = []
    for name, n, *_ in groups:
        x, y = np.concatenate(acc[name][0]), np.concatenate(acc[name][1])
        k = np.arange(len(x))
        out.append(("Figure 11", "embedding space", name, x, y, k, k, "Figure 11"))
    return out


def main():
    rows = {}
    for r in csv.DictReader(open(DATA, encoding="utf-8")):
        rows.setdefault((r["figure"], r["panel"], r["group"]), []).append(r)
    out, per_fig, worst = [], {}, {}
    n_expected = sum(len(v) for v in rows.values())
    for fn in (figure4, figure7, figure11):
        for fig, panel, group, gx, gy, kx, ky, tolkey in fn():
            pub = rows[(fig, panel, group)]
            assert len(pub) == len(gx) == len(gy), (fig, panel, group, len(pub), len(gx))
            tx, ty = TOL[tolkey]
            for i, r in enumerate(pub):
                rec = {"figure": fig, "panel": panel, "group": group, "dot": r["dot"],
                       "x_array_index": int(kx[i]), "y_array_index": int(ky[i])}
                for ax, gen, tol in (("x", gx[i], tx), ("y", gy[i], ty)):
                    p = float(r[ax + "_value"])
                    d = p - float(gen)
                    ok = abs(d) <= tol
                    t = per_fig.setdefault(fig, [0, 0])
                    t[0] += ok
                    t[1] += 1
                    worst[(fig, ax)] = max(worst.get((fig, ax), 0.0), abs(d) / tol)
                    rec[ax + "_published"] = r[ax + "_value"]
                    rec[ax + "_generated"] = repr(float(gen))
                    rec[ax + "_diff"] = "0" if d == 0 else f"{d:.2e}"
                out.append(rec)
    cols = ["figure", "panel", "group", "dot", "x_array_index", "x_published", "x_generated", "x_diff",
            "y_array_index", "y_published", "y_generated", "y_diff"]
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    for fig, (a, n) in per_fig.items():
        print(f"{fig}: {a} of {n} dot coordinates within {TOL_PT} pt of the generated values "
              f"(largest |diff| = {max(worst[(fig, 'x')], worst[(fig, 'y')]):.2f} x tolerance)")
    tot = sum(a for a, n in per_fig.values())
    n_all = sum(n for a, n in per_fig.values())
    assert n_all == 2 * n_expected
    print(f"\n{tot} of {n_all} plotted dot coordinates (Figures 4, 7 and 11) within {TOL_PT} pt of rng(42) randn/rand draws")
    sys.exit(0 if tot == n_all else 1)


if __name__ == "__main__":
    main()
