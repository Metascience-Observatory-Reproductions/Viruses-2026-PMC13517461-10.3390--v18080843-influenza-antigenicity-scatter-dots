"""Consistency checks that need no claim about how the values were made (run after replay.py).

  1. dots per figure and panel, and the dots held at the clipping bounds of Figure 4
  2. other seeds: how many dots the same recipes reproduce when seeded with something other than 42
  3. Figure 4: the statistics printed in the panels against the same statistics computed from the dots
  4. Figure 4: the least-squares coefficients behind the predicted values (they are not round numbers)
  5. Figure 7: the left and middle panels draw the same taxa; the draws that are not plotted
  6. Figure 11: the three groups share the four cluster centres up to a fixed shift
  7. stream bookkeeping: draws and words that no plotted dot uses

Needs numpy and scipy.  Run:  python checks.py
"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

import replay

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(replay.DATA, encoding="utf-8")))


def sel(fig, group=None, panel=None):
    return [r for r in rows if r["figure"] == fig and (group is None or r["group"] == group)
            and (panel is None or r["panel"].startswith(panel))]


def col(rs, k):
    return np.array([float(r[k]) for r in rs])


print("1. Dots read from the PDF")
for fig in ("Figure 4", "Figure 7", "Figure 11"):
    print(f"   {fig}: " + ", ".join(f"{p} / {g}: {sum(1 for r in sel(fig) if (r['panel'], r['group']) == (p, g))}"
                                    for p, g in dict.fromkeys((r["panel"], r["group"]) for r in sel(fig))))
for g in ("A/H1N1", "A/H3N2"):
    x, y = col(sel("Figure 4", g), "x_value"), col(sel("Figure 4", g), "y_value")
    print(f"   Figure 4 {g}: {int((x <= -4.7995).sum())} x at the lower bound -4.8, {int((x >= 0.1495).sum())} at the upper "
          f"bound 0.15; {int((y <= -4.8995).sum())} y at -4.9, {int((y >= 0.2495).sum())} at 0.25")

print("\n2. Same recipes with other seeds (dots within tolerance; Figure 4 x of the A/H1N1 panel, Figure 7 taxa of the left")
print("   panel, Figure 11 x of the historical-observed group)")
pub = {"f4": col(sel("Figure 4", "A/H1N1"), "x_value"), "f7": col(sel("Figure 7", panel="left"), "y_value"),
       "f11": col(sel("Figure 11", "historical-observed"), "x_value")}
tol = {"f4": replay.TOL["Figure 4"][0], "f7": replay.TOL["Figure 7"][1], "f11": replay.TOL["Figure 11"][0]}
best, results = {}, {}
for seed in [42] + [s for s in range(0, 30)] + [41, 43, 123, 1234, 2024, 2025, 2026]:
    replay.SEED = seed
    gen = {"f4": replay.figure4()[0][3], "f7": replay.figure7()[0][4], "f11": replay.figure11()[0][3]}
    results[seed] = {k: int((np.abs(pub[k][:len(gen[k])] - gen[k][:len(pub[k])]) <= tol[k]).sum()) for k in pub}
replay.SEED = 42
print("   seed 42: " + ", ".join(f"{k}: {v} of {len(pub[k])}" for k, v in results[42].items()))
others = [s for s in results if s != 42]
print(f"   {len(others)} other seeds: most dots reproduced by any of them: "
      + ", ".join(f"{k}: {max(results[s][k] for s in others)}" for k in pub))

print("\n3. Figure 4: statistics printed in the panels against the dots (observed x, predicted y)")
printed = {"A/H1N1": (0.389, 0.548, 0.80, 0.77), "A/H3N2": (0.456, 0.631, 0.75, 0.72)}
for g, pr in printed.items():
    rs = sel("Figure 4", g)
    x, y = col(rs, "x_value"), col(rs, "y_value")
    e = y - x
    mine = (np.abs(e).mean(), np.sqrt((e ** 2).mean()), pearsonr(x, y)[0], spearmanr(x, y)[0])
    print(f"   {g} (n = {len(rs)} dots)  MAE {mine[0]:.3f} (printed {pr[0]})  RMSE {mine[1]:.3f} ({pr[1]})  "
          f"r {mine[2]:.3f} ({pr[2]:.2f})  rho {mine[3]:.3f} ({pr[3]:.2f})  mean(y - x) {e.mean():+.4f}")

print("\n4. Figure 4: coefficients of pred = c0 + c1*obs + c2*z2 fitted to the dots not held at a bound")
z = replay.Stream().randn(3700)
for g, n, o1, o2 in (("A/H1N1", 900, 0, 900), ("A/H3N2", 950, 1800, 2750)):
    rs = sel("Figure 4", g)
    x, y = col(rs, "x_value"), col(rs, "y_value")
    m = (x > -4.7995) & (x < 0.1495)
    A = np.c_[np.ones(m.sum()), z[o1:o1 + n][m]]
    cx = np.linalg.lstsq(A, x[m], rcond=None)[0]
    ok = (y > -4.8995) & (y < 0.2495)
    obs = cx[0] + cx[1] * z[o1:o1 + n]
    B = np.c_[np.ones(ok.sum()), obs[ok], z[o2:o2 + n][ok]]
    cy = np.linalg.lstsq(B, y[ok], rcond=None)[0]
    print(f"   {g}: x = {cx[0]:.5f} + {cx[1]:.5f} z1 (largest residual {np.abs(x[m] - A @ cx).max():.1e});  "
          f"y = {cy[0]:.5f} + {cy[1]:.5f} obs + {cy[2]:.5f} z2 (largest residual {np.abs(y[ok] - B @ cy).max():.1e})")

print("\n5. Figure 7")
L, M = sel("Figure 7", panel="left"), sel("Figure 7", panel="middle")
print(f"   left and middle panel: largest difference in Taxa {np.abs(col(L, 'y_value') - col(M, 'y_value')).max():.1e}, "
      f"in Pseudo-time {np.abs(col(L, 'x_value') - col(M, 'x_value')).max():.1e} (the panels differ only in dot colour)")
s = replay.Stream()
taxa = np.concatenate([430 + 180 * s.randn(360), 850 + 210 * s.randn(430), 1280 + 190 * s.randn(390), 600 + 430 * s.rand(180)])
drop = np.flatnonzero((taxa < 0) | (taxa > 1650))
print(f"   {len(taxa)} Taxa draws, {len(drop)} outside [0, 1650] and not plotted: "
      + ", ".join(f"{i}: {taxa[i]:.0f}" for i in drop[:6]) + f" and {len(drop) - 6} more")
s.randn(360); s.randn(430); s.randn(390); s.rand(180)          # the pseudo-time arrays, same sizes
print(f"   words used by the Taxa and Pseudo-time arrays: {s.pos}; the next matched block (right panel) starts at word 15958")

print("\n6. Figure 11: the three groups, per cluster centre (mean of the published dots; recipe centre in brackets)")
cent = [(-2.0, 0.5), (-0.7, 1.6), (0.8, 0.2), (1.8, 1.4)]
for g, n, dx, dy in (("historical-observed", 105, 0.0, 0.0), ("generated-future-like", 65, 0.32, 0.06), ("observed-future", 45, 0.47, 0.10)):
    rs = sel("Figure 11", g)
    out = []
    for k, (cx, cy) in enumerate(cent):
        blk = rs[k * n:(k + 1) * n]
        out.append(f"({col(blk, 'x_value').mean():+.2f} [{cx + dx:+.2f}], {col(blk, 'y_value').mean():+.2f} [{cy + dy:+.2f}])")
    print(f"   {g}: " + "  ".join(out))
print("   the generated-future-like and observed-future groups sit at the historical-observed centre plus a fixed shift")
print("   (+0.32, +0.06) and (+0.47, +0.10); their spreads are sd 0.39 and 0.33 against 0.36")

print("\n7. Stream bookkeeping (draws that no plotted dot uses)")
print("   Figure 4: draws 0-3699 are all plotted dots (900 + 900 + 950 + 950)")
print("   Figure 7: words 5556-15957 (10,402 words) between the left/middle arrays and the right panel; dot colours not matched")
print("   Figure 11: draws 0-4961 precede the first plotted block")
