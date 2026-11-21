"""Read the plotted dots of Figures 4, 7 and 11 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as sources/10.3390--v18080843.pdf
(open access, not redistributed with this repository).  Writes the two CSV files that the other
scripts read:

  axes.csv     the tick marks used to calibrate each axis: figure, page, panel, axis, tick position
               in PDF points, tick label
  <name>.csv   one row per plotted dot: figure, page, panel, group, dot number within the panel,
               drawing order on the page, PDF x and y (pt) and the values read off the axes

How it works.  Every dot is a small filled circle (four Bezier curves); its centre is the centre of
its bounding box.  Dots are kept in the order in which the PDF draws them, which is the order of
the plotted arrays.  Each axis is calibrated by a least-squares line through its tick marks
(a short dark line next to a numeric label): value = a + b * position.  The largest tick residual is
printed.  Two axes have no printed scale:
  * Figure 7, right panel, y axis ("Clade-level schematic density"): the value is the fraction of
    the panel height, 0 at the bottom frame line and 1 at the top frame line;
  * dots of Figure 7 (left and middle panels) are listed with the "Taxa" and "Pseudo-time" scales.
Legend markers are not exported.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--v18080843.pdf"
NAME = "Viruses-2026-PMC13517461-10.3390--v18080843-influenza-antigenicity-scatter-dots"
OUT = HERE / (NAME + ".csv")
AXES = HERE / "axes.csv"

NUM = re.compile(r"^[−-]?\d+(\.\d+)?$")


def label_value(text):
    return float(text.replace("−", "-"))


def dots_of(page, size, kind=("f", "fs"), box=None):
    """Filled circles of one bounding-box size (pt), in drawing order, optionally inside a box."""
    out, order = [], 0
    for d in page.get_drawings():
        order += 1
        r = d["rect"]
        if d["type"] in kind and len(d["items"]) == 4 and abs(r.width - size) < 0.006 and abs(r.height - size) < 0.006:
            x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            if box is None or (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                out.append({"order": order, "x": x, "y": y, "fill": tuple(round(float(v), 3) for v in d["fill"])})
    return out


def tick_marks(page, orient, box):
    """Short dark straight lines inside box.  orient 'x': vertical marks (position = x);
    'y': horizontal marks (position = y)."""
    seen, out = set(), []
    for d in page.get_drawings():
        r = d["rect"]
        if d["type"] != "s" or not d.get("color") or max(d["color"]) > 0.3:
            continue
        if orient == "x" and r.width < 0.01 and 0.8 < r.height < 2.0:
            pos, other = r.x0, r.y0
        elif orient == "y" and r.height < 0.01 and 0.8 < r.width < 2.0:
            pos, other = r.y0, r.x0
        else:
            continue
        x, y = (pos, other) if orient == "x" else (other, pos)
        if box[0] <= x <= box[2] and box[1] <= y <= box[3] and round(pos, 3) not in seen:
            seen.add(round(pos, 3))
            out.append(pos)
    return sorted(out)


def calibrate(page, orient, box, wbox):
    """Match each tick mark in box to the nearest numeric label inside wbox; return (a, b, ticks)."""
    pos = tick_marks(page, orient, box)
    words = [w for w in page.get_text("words") if NUM.match(w[4]) and wbox[0] <= w[0] and w[2] <= wbox[2]
             and wbox[1] <= w[1] and w[3] <= wbox[3]]
    ticks = []
    for p in pos:
        c = lambda w: (w[0] + w[2]) / 2 if orient == "x" else (w[1] + w[3]) / 2
        near = min(words, key=lambda w: abs(c(w) - p), default=None)
        if near is not None and abs(c(near) - p) < 2.0:
            ticks.append((p, label_value(near[4])))
    t = np.array(ticks)
    b, a = np.polyfit(t[:, 0], t[:, 1], 1)
    return a, b, ticks


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    axes_rows, pts = [], []

    def axis(fig, page_no, panel, name, orient, box, wbox):
        a, b, ticks = calibrate(doc[page_no - 1], orient, box, wbox)
        res = max(abs(a + b * p - v) for p, v in ticks)
        print(f"{fig} {panel} {name}: {len(ticks)} ticks, value = {a:.5f} + {b:.7f} * pos, largest tick residual {res:.5f}")
        for p, v in ticks:
            axes_rows.append({"figure": fig, "page": page_no, "panel": panel, "axis": name,
                              "tick_pt": f"{p:.3f}", "tick_label": f"{v:g}"})
        return a, b

    def add(fig, page_no, panel, group, dots, fx, fy, first=0):
        for i, d in enumerate(dots, 1):
            pts.append({"figure": fig, "page": page_no, "panel": panel, "group": group, "dot": first + i,
                        "draw_order": d["order"], "x_pt": f"{d['x']:.4f}", "y_pt": f"{d['y']:.4f}",
                        "x_value": f"{fx[0] + fx[1] * d['x']:.6f}", "y_value": f"{fy[0] + fy[1] * d['y']:.6f}"})

    # ---- Figure 4 (page 10): observed (x) against predicted (y) HI-derived antigenicity -------
    pg = doc[9]
    d4 = dots_of(pg, 1.77, kind=("f",))
    left, right = [d for d in d4 if d["x"] < 292], [d for d in d4 if d["x"] >= 292]
    assert [d["x"] < 292 for d in d4] == [True] * len(left) + [False] * len(right), "panels interleaved"
    for panel, group, ds, xbox, xw, ybox, yw in (
            ("left panel (A/H1N1)", "A/H1N1", left, (170, 410, 290, 413), (170, 412, 290, 420),
             (170, 300, 180, 412), (165, 300, 180, 412)),
            ("middle panel (A/H3N2)", "A/H3N2", right, (300, 410, 420, 413), (300, 412, 420, 420),
             (300, 300, 306, 412), (294, 300, 304, 412))):
        fx = axis("Figure 4", 10, panel, "x: Observed HI-derived antigenicity", "x", xbox, xw)
        fy = axis("Figure 4", 10, panel, "y: Predicted antigenicity", "y", ybox, yw)
        add("Figure 4", 10, panel, group, ds, fx, fy)

    # ---- Figure 7 (page 13) -------------------------------------------------------------------
    pg = doc[12]
    d7 = dots_of(pg, 1.16, kind=("f",))
    assert len(d7) == 2682 and all(d["x"] < 290 for d in d7[:1341]) and all(290 < d["x"] < 435 for d in d7[1341:])
    for panel, ds, xbox, xw, ybox, yw in (
            ("left panel (historical recommended strain)", d7[:1341], (170, 197, 285, 200), (170, 200, 285, 206),
             (170, 70, 181, 200), (168, 70, 180, 200)),
            ("middle panel (FluEvoFormer-ranked strain)", d7[1341:], (305, 197, 420, 200), (305, 200, 420, 206),
             (305, 70, 316, 200), (302, 70, 314, 200))):
        fx = axis("Figure 7", 13, panel, "x: Pseudo-time", "x", xbox, xw)
        fy = axis("Figure 7", 13, panel, "y: Taxa", "y", ybox, yw)
        add("Figure 7", 13, panel, "dots", ds, fx, fy)
    # right panel: three groups of 'fs' dots (orange, yellow, red), drawn one after the other
    dr = dots_of(pg, 1.75, kind=("fs",))
    assert len(dr) == 280
    fx = axis("Figure 7", 13, "right panel (clade-level context)", "x: Date", "x", (440, 197, 556, 200), (440, 199, 556, 206))
    top, bottom = 76.511, 197.959            # frame lines of the panel (no printed y scale)
    fy = (bottom / (bottom - top), -1.0 / (bottom - top))
    for p_, v_ in ((bottom, 0), (top, 1)):
        axes_rows.append({"figure": "Figure 7", "page": 13, "panel": "right panel (clade-level context)",
                          "axis": "y: fraction of panel height (frame lines)", "tick_pt": f"{p_:.3f}", "tick_label": str(v_)})
    colours = {(0.97, 0.71, 0.28): "orange", (0.98, 0.85, 0.34): "yellow", (0.9, 0.4, 0.4): "red"}
    for rgb, name in colours.items():
        ds = [d for d in dr if all(abs(a - b) < 0.006 for a, b in zip(d["fill"], rgb))]
        add("Figure 7", 13, "right panel (clade-level context)", name, ds, fx, fy)

    # ---- Figure 11 (page 17): embedding-space scatter ------------------------------------------
    pg = doc[16]
    fx = axis("Figure 11", 17, "embedding space", "x: Embedding dimension 1", "x", (190, 544, 340, 548), (190, 548, 340, 555))
    fy = axis("Figure 11", 17, "embedding space", "y: Embedding dimension 2", "y", (172, 350, 180, 540), (168, 350, 178, 540))
    box = (170, 350, 340, 545)
    # legend: three markers of 1.87 pt at the top left name the three groups by colour
    leg = dots_of(pg, 1.87, kind=("f", "fs"), box=(175, 350, 190, 370))
    names = {}
    for d in leg:
        word = [w for w in pg.get_text("words") if abs((w[1] + w[3]) / 2 - d["y"]) < 2 and 0 < w[0] - d["x"] < 8]
        line = " ".join(w[4] for w in sorted(pg.get_text("words"), key=lambda w: w[0])
                        if abs((w[1] + w[3]) / 2 - d["y"]) < 2 and 180 < w[0] < 230)
        names[d["fill"]] = line
    print("Figure 11 legend:", names)
    for size, kind in ((1.65, ("f",)), (1.82, ("f",)), (2.02, ("fs",))):
        ds = dots_of(pg, size, kind=kind, box=box)
        group = names[ds[0]["fill"]].strip().lower().replace(" ", "-")
        add("Figure 11", 17, "embedding space", group, ds, fx, fy)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pts[0]))
        w.writeheader()
        w.writerows(pts)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axes_rows[0]))
        w.writeheader()
        w.writerows(axes_rows)
    from collections import Counter
    print(len(pts), "dots:", dict(Counter((p["figure"], p["panel"], p["group"]) for p in pts)))


if __name__ == "__main__":
    main()
