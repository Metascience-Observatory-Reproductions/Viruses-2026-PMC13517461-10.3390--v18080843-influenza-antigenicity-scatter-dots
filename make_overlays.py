"""Overlay the generated values on Figures 4, 7 and 11 of the article PDF.

For each figure: left, the figure as published; right, the same figure with
  - a red ring around every dot that replay.py reproduces (both coordinates within tolerance),
  - a black + at the generated value, at the generated x and y position (converted to PDF points with
    the axis calibration of axes.csv),
  - a grey ring around every extracted dot that is not reproduced,
  - a small label on each reproduced group: its stream positions and constants.

Writes overlays/figure_4_overlay.png, figure_7_overlay.png, figure_11_overlay.png and a close-up
overlays/figure_7_zoom_left_panel.png.  Needs PyMuPDF, NumPy and matplotlib (Pillow only to shrink the
PNGs).  Run replay.py first: it writes compare.csv.  The PDF is read from sources/.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import replay  # noqa: E402  (tolerances only)

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--v18080843.pdf"
OUT = HERE / "overlays"
ZOOM = 6          # render scale (pixels per pt)
RED = "#d62728"

# figure -> (page, crop rectangle in pt, tolerance key per panel prefix, rings: size in pt)
FIGURES = {
    "Figure 4": dict(page=10, crop=(160, 283, 428, 424), ring=3.6,
                     title="Figure 4: {n} of {m} dots reproduced by MATLAB rng(42); randn"),
    "Figure 7": dict(page=13, crop=(160, 64, 560, 214), ring=3.0,
                     title="Figure 7: {n} of {m} dots reproduced by MATLAB rng(42); randn and rand"),
    "Figure 11": dict(page=17, crop=(160, 346, 338, 558), ring=4.4,
                      title="Figure 11: {n} of {m} dots reproduced by MATLAB rng(42); randn"),
}
# labels: (figure, panel prefix, group or None, x pt, y pt, text)
LABELS = [
    ("Figure 4", "left", None, 262, 396, "A/H1N1: x = draws 0-899\n-2.1 + 0.9098 z\ny = draws 900-1799\n-0.4677 + 0.7844 x + 0.5622 z'"),
    ("Figure 4", "middle", None, 388, 396, "A/H3N2: x = draws 1800-2749\n-2.1 + 0.9478 z\ny = draws 2750-3699\n-0.4736 + 0.7738 x + 0.6230 z'"),
    ("Figure 7", "left", None, 201, 98, "Taxa: draws 0-1179 (randn),\n+180 rand; Pseudo-time:\nsame sizes (words 2776-5555)"),
    ("Figure 7", "middle", None, 335, 98, "same dots as the left panel"),
    ("Figure 7", "right", "orange", 478, 124, "orange: 2019.5 + 0.18 z\n(words 15958-)"),
    ("Figure 11", "embedding", "historical-observed", 255, 530, "draws 4962-6681:\n4 centres x 3 groups\nsd 0.36 / 0.39 / 0.33"),
]


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def calibrations():
    """(figure, panel, axis letter) -> (a, b): value = a + b * pt."""
    ticks = {}
    for r in csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")):
        ticks.setdefault((r["figure"], r["panel"], r["axis"][0]), []).append((float(r["tick_pt"]), float(r["tick_label"])))
    out = {}
    for k, t in ticks.items():
        t = np.array(t)
        b, a = np.polyfit(t[:, 0], t[:, 1], 1)
        out[k] = (a, b)
    return out


def shrink(path):
    try:
        from PIL import Image
        im = Image.open(path).convert("RGB")
        im.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)
    except ImportError:
        pass


def main():
    OUT.mkdir(exist_ok=True)
    cal = calibrations()
    comp = {(r["figure"], r["panel"], r["group"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8"))}
    dots = []
    for r in csv.DictReader(open(replay.DATA, encoding="utf-8")):
        c = comp[(r["figure"], r["panel"], r["group"], r["dot"])]
        key = "Figure 7 right" if r["figure"] == "Figure 7" and r["panel"].startswith("right") else r["figure"]
        tx, ty = replay.TOL[key]
        ax_, bx_ = cal[(r["figure"], r["panel"], "x")]
        ay_, by_ = cal[(r["figure"], r["panel"], "y")]
        gx, gy = float(c["x_generated"]), float(c["y_generated"])
        dots.append({"figure": r["figure"], "panel": r["panel"], "group": r["group"], "x": float(r["x_pt"]), "y": float(r["y_pt"]),
                     "gx": (gx - ax_) / bx_, "gy": (gy - ay_) / by_,
                     "ok": abs(float(c["x_diff"])) <= tx and abs(float(c["y_diff"])) <= ty,
                     "dev": max(abs(float(c["x_diff"])) / abs(bx_), abs(float(c["y_diff"])) / abs(by_))})
    doc = fitz.open(PDF)
    for fig, cfg in FIGURES.items():
        page = doc[cfg["page"] - 1]
        f = [d for d in dots if d["figure"] == fig]
        clip = fitz.Rect(*cfg["crop"])
        img = render(page, clip)
        ok = [d for d in f if d["ok"]]
        bad = [d for d in f if not d["ok"]]
        xy = lambda rows, kx="x", ky="y": ([r[kx] for r in rows], [r[ky] for r in rows])
        w_px, h_px = img.shape[1], img.shape[0]
        dpi = 100
        fig_, axes = plt.subplots(1, 2, figsize=(2 * w_px / dpi + 0.2, h_px / dpi + 0.9), dpi=dpi)
        for ax in axes:
            ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
            ax.set_xlim(clip.x0, clip.x1); ax.set_ylim(clip.y1, clip.y0); ax.axis("off")
        axes[0].set_title(f"{fig} as published", fontsize=13)
        axes[1].set_title(cfg["title"].format(n=len(ok), m=len(f)), fontsize=13)
        ax = axes[1]
        pt = lambda diam_pt: (diam_pt * ZOOM * 72 / dpi) ** 2     # marker area (pt^2) for a diameter in page pt
        if bad:
            ax.scatter(*xy(bad), s=pt(cfg["ring"]), facecolors="none", edgecolors="0.55", linewidths=0.8)
        ax.scatter(*xy(ok), s=pt(cfg["ring"]), facecolors="none", edgecolors=RED, linewidths=0.9)
        ax.scatter(*xy(ok, "gx", "gy"), s=pt(cfg["ring"] * 0.55), marker="+", color="black", linewidths=0.8)
        for lf, panel, group, lx, ly, text in LABELS:
            if lf == fig:
                ax.annotate(text, (lx, ly), ha="center", va="center", fontsize=7, color=RED,
                            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RED, lw=0.6, alpha=0.92))
        handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
                   Line2D([], [], ls="", marker="+", color="black", label="generated value"),
                   Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"
                          + (" (none)" if not bad else ""))]
        fig_.legend(handles=handles, loc="lower center", ncol=3, fontsize=11, frameon=False)
        worst = max(d["dev"] for d in ok)
        fig_.text(0.5, 0.045, f"largest |published - generated| in this figure: {worst:.4f} pt, "
                  f"tolerance {replay.TOL_PT} pt", ha="center", fontsize=10, color="0.3")
        fig_.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.11, wspace=0.02)
        name = fig.lower().replace(" ", "_")
        fig_.savefig(OUT / f"{name}_overlay.png")
        plt.close(fig_)
        shrink(OUT / f"{name}_overlay.png")

        if fig == "Figure 7":          # close-up: the left panel's densest part
            zc = fitz.Rect(228, 128, 262, 172)
            zimg = render(page, zc)
            sub = [d for d in f if d["panel"].startswith("left") and zc.x0 <= d["x"] <= zc.x1 and zc.y0 <= d["y"] <= zc.y1]
            fz, axz = plt.subplots(figsize=(5, 5 * zc.height / zc.width + 0.7), dpi=200)
            axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
            axz.scatter(*xy(sub), s=140, facecolors="none", edgecolors=RED, linewidths=0.7)
            axz.scatter(*xy(sub, "gx", "gy"), s=90, marker="+", color="black", linewidths=0.7)
            axz.set_xlim(zc.x0, zc.x1); axz.set_ylim(zc.y1, zc.y0); axz.axis("off")
            axz.set_title(f"Figure 7, left panel (close-up, {len(sub)} dots)\nred ring = published dot, black + = generated value", fontsize=8)
            fz.tight_layout()
            fz.savefig(OUT / "figure_7_zoom_left_panel.png")
            plt.close(fz)
            shrink(OUT / "figure_7_zoom_left_panel.png")
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
