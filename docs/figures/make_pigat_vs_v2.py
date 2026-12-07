"""Figure 1 of the README: PI-GAT vs v2 on the pre-registered test split.

Every number is read from the frozen benchmark record
data/training/pigat_runs/eval.json; nothing is recomputed from test rows.

    pip install matplotlib
    python docs/figures/make_pigat_vs_v2.py
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data" / "training" / "pigat_runs" / "eval.json"
OUT = Path(__file__).with_name("pigat_vs_v2.png")

# validated categorical pair (dataviz reference palette, light surface)
PIGAT, V2, ABL = "#257de0", "#f47230", "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.edgecolor": "#b0b0b0", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
    "legend.frameon": False, "legend.fontsize": 8.8,
})

b = json.loads(EVAL.read_text())["bench"]
arms, boot = b["arms"], b["bootstrap"]["joint_coverage_0954_by_group"]


def style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def panel(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", fontweight="bold", pad=8)


fig, axs = plt.subplots(2, 2, figsize=(13, 9), dpi=200)
fig.subplots_adjust(left=0.13, right=0.97, top=0.89, bottom=0.08, wspace=0.62, hspace=0.42)
plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")

# (a) reliability: joint coverage error across the full level grid -----------------
ax = axs[0, 0]
grid = b["reliability"]["grid"]
series = [
    ("v2 (diagonal)", b["reliability"]["v2"]["diag_joint"]["joint"], V2, "-", "s"),
    ("PI-GAT", b["reliability"]["pigat"]["A4_s1"]["joint"], PIGAT, "-", "o"),
    ("PI-GAT, no conformal layer", b["reliability"]["pigat"]["A4_s1"]["joint_raw"], PIGAT, "--", None),
]
ax.axhline(0, color=INK2, linewidth=0.9)
for name, emp, color, ls, mk in series:
    dev = [100 * (e - g) for e, g in zip(emp, grid)]
    ax.plot(grid, dev, color=color, linestyle=ls, linewidth=2, marker=mk, markersize=4.5,
            markeredgecolor="white", markeredgewidth=0.8, label=name)
ax.set_xlabel("stated coverage of the 3D ellipsoid")
ax.set_ylabel("empirical minus stated (percentage points)")
ax.set_xlim(0, 1.02)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.legend(loc="lower left")
panel(ax, "a", "Calibration: within 3 points, once conformal")
style(ax)

# (b) sharpness by orbit regime ------------------------------------------------------
ax = axs[0, 1]
regimes = [("LEO < 500 km", "leo_low"), ("LEO 500-1000 km", "leo_mid"),
           ("LEO > 1000 km", "leo_high"), ("GEO", "geo")]


def ratio(ld_pigat, ld_v2):
    # ratio of 95.4% ellipsoid volumes = exp(half the log-det difference)
    return math.exp((ld_pigat - ld_v2) / 2)


rows = []
for label, key in regimes:
    r = ratio(arms["A4"]["agg"][f"uncorrected.by_regime.{key}.median_logdet_0954"]["mean"],
              arms["A1"]["diag_joint"]["uncorrected"]["by_regime"][key]["median_logdet_0954"])
    rows.append((label, r, boot["by_regime"][key]["n"]))
ys = list(range(len(rows)))[::-1]
ax.axvline(1, color=V2, linewidth=2)
ax.text(1.07, ys[0] + 0.45, "v2 = 1", color=INK2, va="center", fontsize=8.8)
for y, (label, r, n) in zip(ys, rows):
    ax.plot([r, 1], [y, y], color=GRID, linewidth=2, zorder=1)
    ax.plot(r, y, "o", color=PIGAT, markersize=9, markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    txt = f"{r:.2f}x" if r >= 1 else f"{r:.3f}x"
    ax.text(r * (1.22 if r >= 1 else 0.8), y, txt, va="center",
            ha="left" if r >= 1 else "right", fontsize=8.8, color=INK)
ax.set_yticks(ys, [f"{label}\n{n:,} rows" for label, _, n in rows])
ax.set_xscale("log")
ax.set_xlim(0.03, 6)
ax.xaxis.set_major_formatter(plain)
ax.set_ylim(-0.6, len(rows) - 0.1)
ax.set_xlabel("PI-GAT / v2, median 95.4% ellipsoid volume (log)")
panel(ax, "b", "Sharpness: far smaller in LEO, larger in GEO")
style(ax, "x")

# (c) joint coverage at 95.4% by group, with object-bootstrap CI ----------------------
ax = axs[1, 0]
groups = [("LEO < 500 km", "by_regime", "leo_low"), ("LEO 500-1000 km", "by_regime", "leo_mid"),
          ("LEO > 1000 km", "by_regime", "leo_high"), ("GEO", "by_regime", "geo"),
          ("Payload", "by_type", "PAY"), ("Debris", "by_type", "DEB"),
          ("Context < 1k objects", "by_bucket", "lt1k"), ("Context 1k-10k", "by_bucket", "1k_10k"),
          ("Context >= 10k", "by_bucket", "ge10k")]
ys = list(range(len(groups)))[::-1]
ax.axvline(0.954, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
ax.text(0.9555, len(groups) - 0.25, "nominal 95.4%", ha="left", color=INK2, fontsize=8.5)
for name, color, key, mk, off in [("v2 (diagonal)", V2, "A1", "s", 0.17), ("PI-GAT", PIGAT, "A4_s1", "o", -0.17)]:
    for y, (_, kind, g) in zip(ys, groups):
        s = boot[kind][g][key]
        ax.plot([s["lo"], s["hi"]], [y + off] * 2, color=color, linewidth=2, solid_capstyle="round")
        ax.plot(s["point"], y + off, mk, color=color, markersize=6.5, markeredgecolor="white",
                markeredgewidth=0.9, label=name if y == ys[0] else None)
for sep in (ys[3] - 0.5, ys[5] - 0.5):
    ax.axhline(sep, color=GRID, linewidth=0.8)
ax.set_yticks(ys, [g[0] for g in groups])
ax.set_xlim(0.87, 1.0)
ax.set_ylim(-0.6, len(groups) + 0.2)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("empirical joint coverage at 95.4% (95% object-bootstrap CI)")
ax.legend(loc="upper left")
panel(ax, "c", "Coverage by group: the weak spot is small catalogs")
style(ax, "x")

# (d) ablations: where the gain comes from -----------------------------------------------
ax = axs[1, 1]
abl = [("v2 baseline", None), ("MLP, no graph", "A2"),
       ("edges removed", "A7"), ("diagonal head", "A5"),
       ("no physics terms", "A3"), ("+ conjunction edges", "A6"),
       ("PI-GAT (shipped)", "A4")]
ys = list(range(len(abl)))[::-1]
vol = b["volume_vs_A1"]
for y, (label, arm) in zip(ys, abl):
    if arm is None:
        m, sd, color, mk, size = 1.0, 0.0, V2, "s", 8
    else:
        vals = [vol[f"{arm}_s{s}"]["median_paired_volume_ratio"] for s in range(3)]
        m = sum(vals) / 3
        sd = (sum((v - m) ** 2 for v in vals) / 2) ** 0.5
        color, mk, size = (PIGAT, "o", 9) if arm == "A4" else (ABL, "o", 7)
    ax.errorbar(m, y, xerr=sd if sd else None, fmt=mk, color=color, markersize=size,
                markeredgecolor="white", markeredgewidth=1, elinewidth=1.6, capsize=0)
    ax.text(m * 1.12, y + 0.28, f"{m:.3f}" if arm else "1", fontsize=8.5, color=INK)
ax.set_yticks(ys, [a[0] for a in abl])
ax.set_xscale("log")
ax.set_xlim(0.03, 1.6)
ax.xaxis.set_major_formatter(plain)
ax.set_ylim(-0.6, len(abl) - 0.4)
ax.set_xlabel("median per-row volume ratio vs v2 (log; seed mean, bar = seed sd)")
panel(ax, "d", "Ablations: most of the gain needs no graph")
style(ax, "x")

fig.suptitle("PI-GAT vs v2 on the pre-registered test split: 12,430 TLE pairs, 3,552 held-out objects",
             x=0.015, ha="left", fontsize=12.5, fontweight="bold")
fig.text(0.015, 0.932, "Source: data/training/pigat_runs/eval.json (one test read, 2026-11-30). "
         "CIs resample objects only and are too narrow; see docs/pigat.md 6.0.",
         fontsize=8.8, color=INK2)
fig.savefig(OUT, facecolor="white")
print("wrote", OUT)
