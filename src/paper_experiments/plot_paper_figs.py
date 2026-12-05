r"""Plot Fig. 3 (solo characteristics) and Fig. 4 (2x2 switching) from runs/paper_sims/*.json.

Physical widths match IEEEtran 1:1 (\textwidth = 7.16 in, \columnwidth = 3.50 in):
  - Panel titles "(a) ..." are centered, 10 pt Arial (matching IEEEtran 10 pt body text).
  - All axis labels, ticks, legends, and annotations are 8 pt Arial.
  - All legends sit inside the axes without overlapping any data curve.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "paper_sims"
FIG = ROOT / "paper" / "swarmcycles" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

PT = 8.0
PT_TITLE = 9.0  # 9 pt Arial subfigure titles
plt.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": PT,
    "axes.labelsize": PT,
    "axes.titlesize": PT_TITLE,
    "legend.fontsize": PT,
    "xtick.labelsize": PT,
    "ytick.labelsize": PT,
    "lines.linewidth": 1.25,
    "legend.frameon": False,
    "legend.handlelength": 1.3,
    "legend.handletextpad": 0.4,
    "legend.labelspacing": 0.25,
})

C = {
    "solo": "#1d4ed8",
    "solo_fail": "#dc2626",
    "pair": "#16a34a",
    "locked": "#dc2626",
    "outer": "#2563eb",
    "model": "#111827",
    "grey": "#6b7280",
    "shade": "#fef3c7",
}


def panel(ax, label: str, title: str):
    ax.set_title(f"({label}) {title}", loc="center", pad=4.0, fontweight="normal", fontsize=PT_TITLE)


def zero_cross(xs, ys):
    for i in range(len(xs) - 1):
        if ys[i] * ys[i + 1] <= 0:
            return xs[i] + (xs[i + 1] - xs[i]) * ys[i] / (ys[i] - ys[i + 1])
    return None


def fig3() -> dict:
    s = json.loads((OUT / "solo.json").read_text(encoding="utf-8"))
    # Exact IEEEtran \columnwidth = 3.50 in -> 1:1 scale (2x2 single-column layout)
    fig, axes = plt.subplots(2, 2, figsize=(3.50, 3.02), dpi=350)
    fig.patch.set_facecolor("white")
    ax = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]
    info = {}

    lean_styles = [
        (3.0, "-",  "#1d4ed8", r"$3^\circ$"),
        (6.0, "--", "#d97706", r"$6^\circ$"),
    ]

    # --- Panel (a): Steady-lean flywheel torque vs. speed ---
    ax[0].axhspan(0.0, 1.30, color="#fee2e2", alpha=0.45, lw=0)
    ax[0].axhspan(-1.75, 0.0, color="#dcfce7", alpha=0.42, lw=0)
    ax[0].axhline(0.0, color="#111827", lw=0.65, zorder=2)
    ax[0].axhline(-1.60, color="#475569", ls=":", lw=0.85, zorder=2)
    ax[0].text(0.33, -1.55, r"$-\tau_{\max}$", fontsize=PT - 0.3, color="#475569", ha="left", va="bottom")

    vcs = {}
    for phi, ls, col, lab in lean_styles:
        rows_all = sorted([r for r in s["lean_sweep"] if r["phi_deg"] == phi], key=lambda r: r["v"])
        rows = [r for r in rows_all if not r["fell"]]
        v = np.array([r["v"] for r in rows], dtype=float)
        tf = np.array([r["tau_f_mean"] for r in rows], dtype=float)
        vc = zero_cross(v.tolist(), tf.tolist())
        vcs[phi] = vc
        info[f"v_crit_phi{int(phi)}"] = vc

        ax[0].plot(v, tf, ls, color=col, lw=1.30, label=lab, zorder=4)
        ax[0].plot([vc], [0.0], "o", mfc=col, mec="white", mew=0.65, ms=3.9, zorder=6)

        fell_hi = [r for r in rows_all if r["fell"] and r["v"] > 1.2]
        if fell_hi:
            v_lim = fell_hi[0]["v"]
            ax[0].plot([v[-1], v_lim], [tf[-1], -1.60], ls=":", color=col, lw=0.90, zorder=3)
            ax[0].plot([v_lim], [-1.60], "x", color=col, ms=4.5, mew=1.25, zorder=6)

        # --- Panel (b): Asymptotic flywheel saturation time vs. speed ---
        ts_arr = np.array([r["t_to_sat_s"] for r in rows], dtype=float)
        mask_l = v < vc
        mask_r = v > vc
        v_l = np.append(v[mask_l], vc - 1e-3)
        t_l = np.append(ts_arr[mask_l], 35.0)
        v_r = np.insert(v[mask_r], 0, vc + 1e-3)
        t_r = np.insert(ts_arr[mask_r], 0, 35.0)
        ax[1].plot(v_l, t_l, ls, color=col, lw=1.30, label=lab, zorder=4)
        ax[1].plot(v_r, t_r, ls, color=col, lw=1.30, zorder=4)
        ax[1].axvline(vc, color=col, ls=":", lw=0.80, alpha=0.75, zorder=2)

    ax[0].annotate(
        r"$v_{\mathrm{crit}}$",
        xy=(vcs[3.0], 0.03), xytext=(1.13, 0.36),
        fontsize=PT - 0.2, color="#0f172a", ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.70, shrinkA=0, shrinkB=2),
    )
    ax[0].annotate(
        "",
        xy=(vcs[6.0], 0.03), xytext=(1.06, 0.36),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.70, shrinkA=0, shrinkB=2),
    )
    ax[0].text(1.61, 1.03, "Spin up", fontsize=PT - 0.3, color="#991b1b", ha="right", va="center")
    ax[0].text(0.33, -0.24, "Spin down", fontsize=PT - 0.3, color="#166534", ha="left", va="center")
    ax[0].set_xlim(0.28, 1.65)
    ax[0].set_ylim(-1.72, 1.24)
    ax[0].set_xticks([0.4, 0.8, 1.2, 1.6])
    ax[0].set_xlabel("Speed (m/s)", labelpad=1.5)
    ax[0].set_ylabel("Torque (Nm)", labelpad=1.5)
    panel(ax[0], "a", "Turning torque")
    ax[0].legend(
        loc="lower left",
        bbox_to_anchor=(0.02, 0.14),
        fontsize=PT - 0.2,
        handlelength=0.90,
        handletextpad=0.30,
        borderpad=0.0,
    )
    ax[0].grid(alpha=0.28)

    # Panel (b) formatting: crisp decimal log ticks, compact legend far from peak
    ax[1].set_yscale("log")
    ax[1].set_xlim(0.28, 1.68)
    ax[1].set_ylim(0.11, 22.0)
    ax[1].set_xticks([0.4, 0.8, 1.2, 1.6])
    yticks_b = [0.2, 0.5, 1, 2, 5, 10, 20]
    ax[1].set_yticks(yticks_b)
    ax[1].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax[1].yaxis.set_minor_formatter(NullFormatter())
    ax[1].set_xlabel("Speed (m/s)", labelpad=1.5)
    ax[1].set_ylabel("Sat. time (s)", labelpad=1.5)
    panel(ax[1], "b", "Turn endurance")
    ax[1].legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        fontsize=PT - 0.2,
        handlelength=0.90,
        handletextpad=0.30,
        borderpad=0.0,
    )
    ax[1].grid(alpha=0.28, which="major")

    # --- Panel (c): Solo flywheel saturation under lateral impulse (t=0 at impulse onset) ---
    traces_by_key = {(r["formation"], round(r["J"], 2)): r for r in s["impulse_traces"]}
    t_imp = 1.0
    ax[2].axvspan(0.0, 0.04, color="#f59e0b", alpha=0.42, lw=0, zorder=1)
    ax[2].axhline(1415.0, color="#111827", ls="--", lw=0.80, zorder=2)
    ax[2].text(2.12, 1460.0, "1415 rpm limit", fontsize=PT - 0.4, color="#111827", ha="right", va="bottom")
    ax[2].text(-0.04, 780.0, "Impulse", fontsize=PT - 0.4, color="#b45309", rotation=90, ha="right", va="center")

    c_specs = [
        (("single", 0.06), "#60a5fa", "-", 1.05, "0.06"),
        (("single", 0.10), "#1d4ed8", "-", 1.30, "0.10"),
        (("single", 0.12), "#dc2626", "-", 1.30, "0.12"),
    ]
    for key, col, ls, lw, lab in c_specs:
        if key not in traces_by_key:
            continue
        r = traces_by_key[key]
        tt = np.array(r["t"], dtype=float) - t_imp
        wf = np.clip(np.abs(np.array(r["w_fly_rpm"], dtype=float)), 0.0, 1415.0)
        keep = tt >= -0.28
        ax[2].plot(tt[keep], wf[keep], ls=ls, color=col, lw=lw, label=lab, zorder=4)
        if not r["survived"]:
            ax[2].plot([tt[-1]], [wf[-1]], "x", color=col, ms=4.8, mew=1.35, zorder=6)
            ax[2].text(tt[-1] + 0.07, wf[-1] - 40.0, "Fell", fontsize=PT - 0.4, color=col, ha="left", va="top")

    ax[2].set_xlim(-0.28, 2.18)
    ax[2].set_ylim(-60.0, 1700.0)
    ax[2].set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax[2].set_yticks([0, 500, 1000, 1415])
    ax[2].set_xlabel("Time (s)", labelpad=1.5)
    ax[2].set_ylabel("Flywheel (rpm)", labelpad=1.5)
    panel(ax[2], "c", "Flywheel limit")
    leg_c = ax[2].legend(
        loc="center right",
        bbox_to_anchor=(0.98, 0.46),
        title="J (Nms)",
        title_fontsize=PT - 0.4,
        fontsize=PT - 0.2,
        handlelength=0.85,
        handletextpad=0.28,
        borderpad=0.0,
    )
    leg_c._legend_box.align = "left"
    ax[2].grid(alpha=0.28)

    # --- Panel (d): Lateral impulse capacity envelope (Solo vs. 1x2 pair, log J axis) ---
    solo_ok = [r for r in s["impulse"]["single"] if r["survived"]]
    solo_fail = [r for r in s["impulse"]["single"] if not r["survived"]]
    pair_ok = [r for r in s["impulse"]["side_1x2"] if r["survived"]]
    pair_fail = [r for r in s["impulse"]["side_1x2"] if not r["survived"]]

    js_s = [r["J"] for r in solo_ok]
    rs_s = [r["max_roll_deg"] for r in solo_ok]
    ax[3].plot(js_s, rs_s, "-o", color=C["solo"], lw=1.30, ms=2.7, label="Solo", zorder=5.5)
    if solo_fail:
        jf = solo_fail[0]["J"]
        ax[3].plot([js_s[-1], jf], [rs_s[-1], 40.0], "-", color=C["solo"], lw=1.30, zorder=5.2)
        ax[3].plot([jf], [40.0], "x", color=C["solo_fail"], ms=4.8, mew=1.35, zorder=6.5)

    js_p = [r["J"] for r in pair_ok]
    rs_p = [r["max_roll_deg"] for r in pair_ok]
    ax[3].plot(js_p, rs_p, "-s", color=C["pair"], lw=1.30, ms=2.5, label="Pair (1\u00d72)", zorder=4.5)
    if pair_fail:
        jf_p = pair_fail[0]["J"]
        ax[3].plot([js_p[-1], jf_p], [rs_p[-1], 40.0], "-", color=C["pair"], lw=1.30, zorder=4.2)
        ax[3].plot([jf_p], [40.0], "x", color=C["solo_fail"], ms=4.8, mew=1.35, zorder=6.5)

    ax[3].axhline(40.0, color="#475569", ls=":", lw=0.80, zorder=2)
    ax[3].text(0.020, 41.4, "Tip-over", fontsize=PT - 0.4, color="#475569", ha="left", va="bottom")

    # 42x capacity gain arrow at y=36.0 (short neutral caliper tick at j0=0.10; no vertical blue line!)
    j0, j1 = float(s["J_max_solo"]), float(s["J_max_pair_tested"])
    ratio_x = int(round(j1 / j0))
    y_arr = 36.0
    ax[3].plot([j0, j0], [y_arr - 2.1, y_arr + 2.1], "-", color="#0f172a", lw=0.95, zorder=7)
    ax[3].annotate(
        "", xy=(j1, y_arr), xytext=(j0, y_arr),
        arrowprops=dict(arrowstyle="<->", color="#0f172a", lw=1.10, shrinkA=0, shrinkB=1.8),
        zorder=8,
    )
    x_txt = 0.68
    ax[3].text(
        x_txt, y_arr - 1.4,
        rf"$\mathbf{{{ratio_x}\times}}$" + "\n" + f"({j0:.2f}" + r"$\to$" + f"{j1:.1f})",
        fontsize=PT - 0.3, color="#0f172a", ha="center", va="top", linespacing=1.08, zorder=8,
    )

    ax[3].set_xscale("log")
    ax[3].set_xlim(0.016, 7.2)
    ax[3].set_ylim(-2.5, 49.5)
    xticks_d = [0.02, 0.1, 0.5, 2, 5]
    ax[3].set_xticks(xticks_d)
    ax[3].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax[3].xaxis.set_minor_formatter(NullFormatter())
    ax[3].set_yticks([0, 10, 20, 30, 40])
    ax[3].set_xlabel("Impulse (Nms)", labelpad=1.5)
    ax[3].set_ylabel("Peak roll (°)", labelpad=1.5)
    panel(ax[3], "d", "Impulse capacity")
    # Place Solo / Pair (1x2) legend cleanly in the empty pocket [0.13 .. 2.5] x [13 .. 25 deg]
    ax[3].legend(
        loc="center left",
        bbox_to_anchor=(0.325, 0.39),
        fontsize=PT - 0.3,
        handlelength=0.72,
        handletextpad=0.22,
        borderpad=0.0,
    )
    ax[3].grid(alpha=0.28, which="major")

    fig.tight_layout(pad=0.25, w_pad=0.65, h_pad=0.70)
    fig.savefig(FIG / "fig3_solo.pdf", facecolor="white")
    fig.savefig(OUT / "fig3_solo.png", dpi=350, facecolor="white")
    plt.close(fig)
    info["J_max_solo"] = s["J_max_solo"]
    info["J_first_fail_solo"] = s["J_first_fail_solo"]
    info["J_max_pair"] = s["J_max_pair_tested"]
    return info


def rolling_mean_minmax(y: np.ndarray, half_win: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(y)
    ym, ylo, yhi = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        s = y[max(0, i - half_win): min(n, i + half_win + 1)]
        ym[i] = float(np.mean(s))
        ylo[i] = float(np.min(s))
        yhi[i] = float(np.max(s))
    return ym, ylo, yhi


def fig4() -> dict:
    g = json.loads((OUT / "grid.json").read_text(encoding="utf-8"))
    L, L2, O = g["turn_locked"], g["turn_locked_2w"], g["turn_outer"]
    t_raw = np.array(O["t"], dtype=float)
    # Shift time by 1.0 s so t=0 starts in steady 0.6 m/s straight cruise
    T0 = 1.0
    mask = t_raw >= T0
    t = t_raw[mask] - T0
    t_turn_s = 2.0 - T0
    t_turn_e = 2.0 + (math.pi / 2.0) / 0.4 - T0  # ~4.93 s
    t_relatch = t_turn_e + float(O["relatch_after_exit_s"])  # ~5.91 s

    tau_L_raw = np.array(L["tau_peak"], dtype=float)[mask]
    tau_L2_raw = np.array(L2["tau_peak"], dtype=float)[mask]
    tau_O_raw = np.array(O["tau_peak"], dtype=float)[mask]
    tau_L_mean, tau_L_lo, tau_L_hi = rolling_mean_minmax(tau_L_raw, half_win=7)
    tau_L2_mean, _, _ = rolling_mean_minmax(tau_L2_raw, half_win=7)

    vlat_L_raw = np.array(L["vlat_mean_mms"], dtype=float)[mask]
    vlat_L2_raw = np.array(L2["vlat_mean_mms"], dtype=float)[mask]
    vlat_O_raw = np.array(O["vlat_mean_mms"], dtype=float)[mask]
    vlat_L_mean, vlat_L_lo, vlat_L_hi = rolling_mean_minmax(vlat_L_raw, half_win=7)
    vlat_L2_mean, _, _ = rolling_mean_minmax(vlat_L2_raw, half_win=7)

    gap_mm = np.array(O["gap_mm"], dtype=float)[mask]
    hinge_deg = np.abs(np.array(O["h1_deg"], dtype=float)[mask])

    # Exact IEEEtran \columnwidth = 3.50 in, UNIFORM 2x2 grid (all 4 boxes identical width & height!) over 3-frame sequence
    FIG_W, FIG_H = 3.50, 3.94
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=350)
    fig.patch.set_facecolor("white")

    C_L2 = "#475569"  # muted slate-grey dashed for matched front-2w locked ablation

    W_BOX = 0.300     # identical width for all 4 panels (1.050 in)
    H_BOX_IN = 0.74   # identical height for all 4 panels (0.740 in) -> exact aspect W/H = 1.419
    H_BOX = H_BOX_IN / FIG_H
    X_L, X_R = 0.140, 0.590
    Y_R1 = 3.00 / FIG_H
    Y_R2 = 1.76 / FIG_H
    a = fig.add_axes([X_L, Y_R1, W_BOX, H_BOX])
    b = fig.add_axes([X_R, Y_R1, W_BOX, H_BOX])
    c = fig.add_axes([X_L, Y_R2, W_BOX, H_BOX])
    d = fig.add_axes([X_R, Y_R2, W_BOX, H_BOX])

    # (a) Contact lateral slip
    a.axvspan(t_turn_s, t_turn_e, color=C["shade"], alpha=0.82, lw=0)
    a.fill_between(t, vlat_L_lo, vlat_L_hi, color=C["locked"], alpha=0.20, lw=0)
    a.plot(t, vlat_L_mean, color=C["locked"], lw=1.15, label="locked (4w)")
    a.plot(t, vlat_L2_mean, color=C_L2, ls="--", lw=1.0, label="locked (2w)")
    a.plot(t, vlat_O_raw, color=C["outer"], lw=1.2, label="outer-rel. (2w)")
    a.set_xlim(0, float(t[-1]))
    a.set_xticks([0, 2, 4, 6, 8])
    a.set_ylim(-4, 108)
    a.set_yticks([0, 30, 60, 90])
    a.set_ylabel(r"$|v_{\mathrm{lat}}|$ (mm/s)", labelpad=1.5)
    a.set_xlabel("Time (s)", labelpad=1.5)
    panel(a, "a", "Contact lateral slip")
    a.text(3.0, 21, r"35$\times$", fontsize=PT, fontweight="bold", color=C["outer"], ha="center")
    a.grid(alpha=0.28)

    # (b) Peak motor torque (with matched 2w locked ablation)
    b.axvspan(t_turn_s, t_turn_e, color=C["shade"], alpha=0.82, lw=0)
    b.fill_between(t, tau_L_lo, tau_L_hi, color=C["locked"], alpha=0.20, lw=0)
    b.plot(t, tau_L_mean, color=C["locked"], lw=1.15, label="locked (4w)")
    b.plot(t, tau_L2_mean, color=C_L2, ls="--", lw=1.0, label="locked (2w)")
    b.plot(t, tau_O_raw, color=C["outer"], lw=1.2, label="outer-rel.")
    b.axhline(1.8, color="#64748b", ls=":", lw=0.78)
    b.text(0.22, 1.87, "limit", fontsize=PT - 0.8, color="#64748b", ha="left", va="bottom")
    b.set_xlim(0, float(t[-1]))
    b.set_xticks([0, 2, 4, 6, 8])
    b.set_ylim(-0.08, 2.38)
    b.set_yticks([0.0, 0.9, 1.8])
    b.set_xlabel("Time (s)", labelpad=1.5)
    b.set_ylabel("Peak torque (Nm)", labelpad=1.5)
    panel(b, "b", "Peak motor torque")
    b.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.98),
        fontsize=PT - 1.2,
        handlelength=0.80,
        handletextpad=0.22,
        labelspacing=0.14,
        borderpad=0.12,
        borderaxespad=0.05,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.88,
    )
    b.grid(alpha=0.28)

    # (c) Actual XY ground tracks (exact 1:1 equal meters filling the FULL identical W_BOX x H_BOX!)
    for run, col, ls, lbl in [
        (L, C["locked"], "-", "4w"),
        (L2, C_L2, "--", "2w"),
        (O, C["outer"], "-", "outer"),
    ]:
        x_p = np.array(run["x"], dtype=float)[mask]
        y_p = np.array(run["y"], dtype=float)[mask]
        c.plot(x_p - x_p[0], y_p - y_p[0], color=col, ls=ls, lw=1.2, label=lbl)
    x_o = np.array(O["x"], dtype=float)[mask]
    y_o = np.array(O["y"], dtype=float)[mask]
    i_rel = int(np.searchsorted(t, t_relatch))
    xr_pt, yr_pt = x_o[i_rel] - x_o[0], y_o[i_rel] - y_o[0]
    c.plot(xr_pt, yr_pt, "o", color=C["pair"], ms=3.8, zorder=6)
    c.annotate("re-latch", xy=(xr_pt - 0.12, yr_pt),
               xytext=(-1.30, 2.10), fontsize=PT - 0.8, color=C["pair"],
               arrowprops=dict(arrowstyle="->", color=C["pair"], lw=0.8))
    # Exact 1:1 data aspect matching box ratio W_BOX*FIG_W / H_BOX_IN = 1.050 / 0.740 = 1.4189
    y_lo, y_hi = -0.35, 4.15   # span = 4.50 m
    x_span = (y_hi - y_lo) * (W_BOX * FIG_W / H_BOX_IN)  # 6.385 m
    x_mid = 1.35
    c.set_xlim(x_mid - 0.5 * x_span, x_mid + 0.5 * x_span)
    c.set_ylim(y_lo, y_hi)
    c.set_aspect("equal", adjustable="box")
    c.set_xticks([-1, 0, 1, 2, 3, 4])
    c.set_yticks([0, 2, 4])
    c.set_xlabel("x (m)", labelpad=1.5)
    c.set_ylabel("y (m)", labelpad=1.5)
    panel(c, "c", "Ground tracks (XY)")
    c.text(3.35, 1.15, "84.4°", fontsize=PT - 0.9, color=C["locked"], ha="center")
    c.text(0.55, 3.55, "91.6°", fontsize=PT - 0.9, color=C["outer"], ha="center")
    c.grid(alpha=0.28)

    # (d) Port gap & inner hinge angle (dual y-axes cleanly on outer right margin!)
    d.axvspan(t_turn_s, t_turn_e, color=C["shade"], alpha=0.82, lw=0)
    ln1 = d.plot(t, gap_mm, color=C["outer"], lw=1.2, label="gap")
    d.axvline(t_relatch, color=C["pair"], ls=":", lw=0.95)
    d.text(t_relatch + 0.24, 46, "re-latch", fontsize=PT - 0.7, color=C["pair"], rotation=90, ha="left", va="center")
    d.set_xlim(0, float(t[-1]))
    d.set_xticks([0, 2, 4, 6, 8])
    d.set_ylim(-4, 94)
    d.set_yticks([0, 40, 80])
    d.set_xlabel("Time (s)", labelpad=1.5)
    d.set_ylabel("Gap (mm)", color=C["outer"], labelpad=1.2)
    d.tick_params(axis="y", colors=C["outer"])

    d2 = d.twinx()
    HINGE_COL = "#92400e"  # warm bronze/umber (distinct from #475569 locked-2w, #dc2626 red, #2563eb blue, #16a34a green)
    ln2 = d2.plot(t, hinge_deg, color=HINGE_COL, ls="--", lw=1.1, label="hinge")
    d2.set_ylim(-1.0, 30.0)
    d2.set_yticks([0, 15, 30])
    d2.set_ylabel("Hinge (°)", color=HINGE_COL, labelpad=1.5)
    d2.tick_params(axis="y", colors=HINGE_COL)
    panel(d, "d", "Gap & hinge")
    lns = ln1 + ln2
    d.legend(
        lns, [l.get_label() for l in lns],
        loc="center", bbox_to_anchor=(0.38, 0.62),
        fontsize=PT - 0.8, handlelength=0.65, handletextpad=0.22, borderpad=0.0, borderaxespad=0.0,
    )
    d.grid(alpha=0.28)

    # --- (e) Full-width 3-frame MuJoCo simulation sequence spanning [0.025, 0.975] of column width! ---
    X_LEFT_C = 0.025 * FIG_W
    X_RIGHT_C = 0.975 * FIG_W
    GAP_IN = 0.075
    SQ_IN = (X_RIGHT_C - X_LEFT_C - 2.0 * GAP_IN) / 3.0  # ~1.058 in square per frame!
    Y_BOT_IN = 0.19

    meta = json.loads((OUT / "grid_2x2_seq_meta.json").read_text(encoding="utf-8"))
    tags = ["locked", "midturn", "relatch"]
    captions_c = ["1. Locked", "2. Outer-released", "3. Re-latched"]

    CROP = 540
    X0_C, Y0_C = 50, 50
    sub_axes = []
    for i, (tag, cap_lbl) in enumerate(zip(tags, captions_c)):
        xi_in = X_LEFT_C + i * (SQ_IN + GAP_IN)
        ax_i = fig.add_axes([xi_in / FIG_W, Y_BOT_IN / FIG_H, SQ_IN / FIG_W, SQ_IN / FIG_H])
        sub_axes.append(ax_i)
        im = np.array(Image.open(OUT / f"grid_2x2_seq_{tag}.png").convert("RGB"))
        patch = im[Y0_C: Y0_C + CROP, X0_C: X0_C + CROP]
        ax_i.imshow(patch, interpolation="bilinear", extent=(X0_C, X0_C + CROP, Y0_C + CROP, Y0_C))
        ax_i.set_xlim(X0_C, X0_C + CROP)
        ax_i.set_ylim(Y0_C + CROP, Y0_C)
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        for sp in ax_i.spines.values():
            sp.set_edgecolor("#64748b")
            sp.set_linewidth(0.75)
        ax_i.set_xlabel(cap_lbl, fontsize=PT, labelpad=2.5, color="#0f172a")

    sub_axes[1].set_title("(e) Switching sequence (MuJoCo)", loc="center", pad=4.0, fontweight="normal", fontsize=PT_TITLE)

    # Exact Fig. 1 visual language: C_HINGE="#0f766e" passive rear hinge bullseye & C_GAP="#dc2626" open port gap caliper
    from matplotlib.patches import Circle, Polygon
    C_HINGE_F1 = "#0f766e"
    C_GAP_F1 = "#dc2626"

    def draw_f1_hinge_ring(ax_s: plt.Axes, xy: tuple[float, float], r_px: float = 16.5) -> None:
        ax_s.add_patch(Circle(xy, radius=r_px, facecolor="none", edgecolor="#ffffff", lw=2.0, zorder=6.0))
        ax_s.add_patch(Circle(xy, radius=r_px, facecolor=(0.80, 0.98, 0.95, 0.32), edgecolor=C_HINGE_F1, lw=1.25, zorder=6.2))
        ax_s.add_patch(Circle(xy, radius=4.8, facecolor=C_HINGE_F1, edgecolor="#ffffff", lw=0.45, zorder=6.4))

    u_pitch_px = float(meta["locked"]["coupler_center"][1] - meta["locked"]["hinge_pin"][1])

    # Frame 1 (1. Locked): Rightward travel arrow (->) + BOTH inner & outer connected rear hinges (2 greens)
    a0 = sub_axes[0]
    a0.annotate(
        "", xy=(568, 86), xytext=(430, 86),
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.35, mutation_scale=8.5),
    )
    ph1_in = meta["locked"]["hinge_pin"]
    yaw1_r = math.radians(float(meta["locked"]["yaw_deg"]))
    ph1_out = [ph1_in[0] + u_pitch_px * math.sin(yaw1_r), ph1_in[1] + u_pitch_px * math.cos(yaw1_r)]
    draw_f1_hinge_ring(a0, (ph1_in[0], ph1_in[1]))
    draw_f1_hinge_ring(a0, (ph1_out[0], ph1_out[1]))

    # Frame 2 (2. Outer-released): Smooth CCW 90-deg turn arrow + 1 green (retained inner hinge) + 1 red (open outer gap)
    a1 = sub_axes[1]
    a1.annotate(
        "", xy=(185, 68), xytext=(78, 155),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.38", color="#0f172a", lw=1.35, mutation_scale=8.5),
    )
    ph2_in = meta["midturn"]["hinge_pin"]
    draw_f1_hinge_ring(a1, (ph2_in[0], ph2_in[1]))

    p_m = np.array(meta["midturn"]["r2_mouth"], dtype=float)
    p_t = np.array(meta["midturn"]["r0_tip"], dtype=float)
    dvec = p_t - p_m
    L_gap = float(np.linalg.norm(dvec))
    dnorm = dvec / (L_gap + 1e-9)
    p_m_bar = p_m + dnorm * 1.4
    p_t_bar = p_t - dnorm * 1.4
    tan_m = np.array(meta["midturn"].get("r2_tan", [-dnorm[1], dnorm[0]]), dtype=float) * 16.0
    tan_t = np.array(meta["midturn"].get("r0_tan", [-dnorm[1], dnorm[0]]), dtype=float) * 16.0
    for ep, tan_v in ((p_m_bar, tan_m), (p_t_bar, tan_t)):
        a1.plot([ep[0] - tan_v[0], ep[0] + tan_v[0]], [ep[1] - tan_v[1], ep[1] + tan_v[1]], color="white", lw=2.2, solid_capstyle="round", zorder=6.0)
        a1.plot([ep[0] - tan_v[0], ep[0] + tan_v[0]], [ep[1] - tan_v[1], ep[1] + tan_v[1]], color=C_GAP_F1, lw=1.25, solid_capstyle="round", zorder=6.8)
    u_perp_g = np.array([-dnorm[1], dnorm[0]])
    hl_g = min(10.5, 0.24 * L_gap)
    hw_g = 0.62 * hl_g
    ps0 = p_m_bar + (1.0 + 0.85 * hl_g) * dnorm
    ps1 = p_t_bar - (1.0 + 0.85 * hl_g) * dnorm
    a1.plot([ps0[0], ps1[0]], [ps0[1], ps1[1]], color=C_GAP_F1, lw=1.10, solid_capstyle="butt", zorder=6.6)
    for tip_p, dir_v in ((p_m_bar + 1.0 * dnorm, -dnorm), (p_t_bar - 1.0 * dnorm, dnorm)):
        base_p = tip_p - hl_g * dir_v
        tri_g = np.array([tip_p, base_p + hw_g * u_perp_g, base_p - hw_g * u_perp_g])
        a1.add_patch(Polygon(tri_g, closed=True, facecolor=C_GAP_F1, edgecolor=C_GAP_F1, lw=0.30, joinstyle="round", zorder=6.9))

    # Frame 3 (3. Re-latched): Upward travel arrow (^) + BOTH inner & re-latched outer rear hinges (2 greens)
    a2 = sub_axes[2]
    a2.annotate(
        "", xy=(556, 66), xytext=(556, 200),
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.35, mutation_scale=8.5),
    )
    ph3_in = meta["relatch"]["hinge_pin"]
    yaw3_r = math.radians(float(meta["relatch"]["yaw_deg"]))
    ph3_out = [ph3_in[0] + u_pitch_px * math.sin(yaw3_r), ph3_in[1] + u_pitch_px * math.cos(yaw3_r)]
    draw_f1_hinge_ring(a2, (ph3_in[0], ph3_in[1]))
    draw_f1_hinge_ring(a2, (ph3_out[0], ph3_out[1]))
    fig.savefig(FIG / "fig4_2x2.pdf", facecolor="white")
    fig.savefig(OUT / "fig4_2x2.png", dpi=350, facecolor="white")
    plt.close(fig)
    return {
        "snapshot_gap_mm": meta["midturn"]["gap_mm"],
        "snapshot_hinge_deg": meta["midturn"]["hinge_deg"],
        "turn_locked": {k: v for k, v in L.items() if not isinstance(v, list)},
        "turn_outer": {k: v for k, v in O.items() if not isinstance(v, list)},
    }


if __name__ == "__main__":
    i3 = fig3()
    i4 = fig4()
    print(json.dumps({"fig3": i3, "fig4": i4}, indent=1))
    (OUT / "figure_numbers.json").write_text(json.dumps({"fig3": i3, "fig4": i4}, indent=2), encoding="utf-8")
