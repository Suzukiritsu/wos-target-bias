"""Figures for the README (static PNGs, light surface; palette and marks follow the dataviz reference palette).
fig1: mean target / exact value against frequency k at the outermost grid radius (prediction lines, measurement dots).
fig2: test error against walk-step budget for each target type, with the predicted bias floors.
Run: python src/figures.py"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
SURF, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
C2D = 0.3399328322


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASE)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig1():
    P = json.load(open(os.path.join(RES, "predictions.json")))
    R = np.array(P["radii"]); i = len(R) - 1; r = R[i]
    k = np.arange(9)
    fig, ax = plt.subplots(figsize=(6.4, 3.9), facecolor=SURF)
    style(ax)
    for j, (name, eps) in enumerate([("shell_1e-2", 1e-2), ("shell_2e-2", 2e-2)]):
        col = SLOT[j]
        pred = np.array(P["rules"][name]["mean_output"])[:, i] / r ** k
        m = json.load(open(os.path.join(RES, f"measured_{name}.json")))
        meas = np.array(m["mean"])[i] / r ** k
        se = np.array(m["se"])[i] / r ** k
        ax.plot(k, 1 + C2D * k * eps, color=col, lw=1.2, ls=(0, (4, 3)))
        ax.plot(k, pred, color=col, lw=2)
        ax.errorbar(k, meas, yerr=2 * se, fmt="o", ms=5, color=col, mec=SURF, mew=1.5, elinewidth=1, capsize=0)
        ax.annotate(f"shell ε = {eps:g}", (8, pred[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.plot([], [], color=INK2, lw=2, label="exact prediction (1D chain)")
    ax.plot([], [], color=INK2, lw=1.2, ls=(0, (4, 3)), label="first order: 1 + c k ε, c = 0.340")
    ax.plot([], [], "o", color=INK2, ms=5, label="Monte Carlo, 4·10⁶ walks (±2 s.e.)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK2)
    ax.set_xlabel("Fourier mode k of the boundary data", color=INK2, fontsize=9.5)
    ax.set_ylabel("mean target / exact value", color=INK2, fontsize=9.5)
    ax.set_title(f"Targets inflate mode k by about 1 + 0.34·k·ε (walks started at radius {r:.3f})",
                 fontsize=10.5, color=INK, loc="left")
    ax.set_xlim(-0.3, 9.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_inflation.png"), dpi=200, facecolor=SURF)


# (arm, label, colour, uncorrected twin?) -- a shell and its two-shell corrected version share a colour; the
# uncorrected one is dashed (left) or hatched (right).
ARMS = [("a_wosno", "(a) WoS-NO 2D rule", SLOT[0], False), ("b_fine", "(b) shell 1e-5, no cap", SLOT[1], False),
        ("c25", "(c) cut at 25, own value", SLOT[2], False), ("c4", "(c) cut at 4, own value", SLOT[3], False),
        ("d25", "(d) (c) + Rhee–Glynn", SLOT[7], False),
        ("shell_1e-2", "shell 1e-2", SLOT[4], True), ("two_1e-2", "shell 1e-2, corrected", SLOT[4], False),
        ("shell_2e-2", "shell 2e-2", SLOT[6], True), ("two_2e-2", "shell 2e-2, corrected*", SLOT[6], False)]


def fig2():
    fl = json.load(open(os.path.join(RES, "bias_floor.json")))
    S = {(o["learner"], o["arm"], o["budget"]): o for o in json.load(open(os.path.join(RES, "train_summary.json")))}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.4, 4.3), facecolor=SURF, gridspec_kw={"width_ratios": [1.15, 1]})
    style(ax); style(bx)
    # left: exact learner against budget
    for arm, lab, col, twin in ARMS:
        if arm == "d25":
            continue
        pts = sorted((b, S[("exact", arm, b)]["err_mean"]) for b in (1000000, 10000000, 100000000) if ("exact", arm, b) in S)
        if not pts:
            continue
        b, m = map(np.array, zip(*pts))
        ax.plot(b, m, color=col, lw=2, ls=(0, (5, 2)) if twin else "-", marker="o", ms=5, mec=SURF, mew=1.5, label=lab)
        floor = S[("exact", arm, 100000000)]["floor"]
        if floor > 1.5e-3:
            ax.axhline(floor, color=col, lw=1, ls=(0, (1, 3)))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1.5e-3, 0.12)
    ax.set_xlabel("walk steps spent on training targets", color=INK2, fontsize=9.5)
    ax.set_ylabel("test error (relative L2)", color=INK2, fontsize=9.5)
    ax.set_title("Exact learner: error against budget", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.6, labelcolor=INK2, loc="lower left", handlelength=3.4)
    # right: FNO at 1e8 steps, final model, bars with seed spread and the predicted floor
    rows = []
    for arm, lab, col, twin in ARMS:
        o = S.get(("fno", arm, 100000000))
        if o:
            rows.append((o["err_mean"], o["err_sd"], o["floor"], lab, col, twin))
    rows.sort()
    y = np.arange(len(rows))
    for i, (m, sd, floor, lab, col, twin) in enumerate(rows):
        if twin:
            bx.barh(i, m, height=0.62, color=SURF, edgecolor=col, linewidth=1.4, hatch="////")
        else:
            bx.barh(i, m, height=0.62, color=col, edgecolor=SURF, linewidth=2)
        bx.errorbar(m, i, xerr=sd, color=INK2, lw=1, capsize=2)
        bx.plot([floor, floor], [i - 0.36, i + 0.36], color=INK, lw=1.6)
        bx.text(m + sd + 0.0012, i, f"{100*m:.2f}%", va="center", fontsize=8, color=INK2)
    bx.set_yticks(y); bx.set_yticklabels([r[3] for r in rows], fontsize=8, color=INK2)
    bx.set_xlim(0, 0.075)
    bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    bx.set_xlabel("test error at 10⁸ walk steps (relative L2)", color=INK2, fontsize=9.5)
    bx.set_title("FNO (0.53M parameters), final model", fontsize=10, color=INK, loc="left")
    bx.grid(axis="y", visible=False)
    fig.text(0.01, 0.035, "dotted (left) and black ticks (right): predicted bias floor, computed before training; "
             "(b)'s floor, 1e-5, is off the left axis; mean ± s.d. over 3 seeds; dashed or hatched: the same shell "
             "without the two-shell correction", fontsize=7.6, color=MUTED)
    fig.text(0.01, 0.008, "* at ε = 0.02 the outermost grid ring starts inside the 2ε shell, where the correction "
             "overshoots (result 5)", fontsize=7.6, color=MUTED)
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    fig.savefig(os.path.join(FIG, "fig2_budget.png"), dpi=200, facecolor=SURF)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig1()
    fig2()
