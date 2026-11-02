"""Figure 3 (feature-representation robustness) and Supplementary Figure S2."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *
set_style()
R = pd.read_csv(DATA / "all_configs_recomputed_from_ledgers.csv")
C = pd.read_csv(STAT / "contrast_results.csv")
rf = R[(R.model == "rf") & R.arm.isin(["main", "restricted", "acc_simple"])]
def g(e, w, sensor):
    return rf[(rf.experiment == e) & (rf.window == w) & (rf.sensor == sensor)].iloc[0]

# ---- Panel A rows: (label, sensor key, colour key, marker, filled)
rowsA = [("Full, original (245)", "Full", "Full", True), ("Full, restricted (28)", "restricted_Full", "Full", False),
         ("ACC-only, original (105)", "ACC-only", "ACC-only", True), ("ACC-only, restricted (12)", "restricted_ACC-only", "ACC-only", False),
         ("No-ACC, original (140)", "No-ACC", "No-ACC", True), ("No-ACC, restricted (16)", "restricted_No-ACC", "No-ACC", False),
         ("ACC-simple (6)", "ACC-simple", "ACC-simple", True)]
fig = plt.figure(figsize=(DOUBLE, 112 * MM))
gs = fig.add_gridspec(2, 3, left=0.215, right=0.99, top=0.92, bottom=0.2, hspace=0.7, wspace=0.12,
                      width_ratios=[1, 1, 0.0001])
src = []
axA = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
ypos = np.arange(len(rowsA))[::-1]
for ax, e in zip(axA, ["E1", "E2"]):
    for (lab, key, ck, filled), y in zip(rowsA, ypos):
        r = g(e, "1min", key); c = COL[ck]; mk = MK[ck]
        ax.errorbar(r.f1_mean, y, xerr=[[r.f1_mean - r.ci_low], [r.ci_high - r.f1_mean]], fmt=mk, color=c, mfc=c if filled else "white",
                    mec=c, ms=4.6, mew=1.1, elinewidth=0.8, capsize=2)
        src.append(dict(panel="A", experiment=e, window="1min", representation=lab, f1_mean=r.f1_mean, ci_low=r.ci_low, ci_high=r.ci_high, configuration_id=r.configuration_id))
    for y0 in (ypos[0], ypos[2], ypos[4]):  # slate-blue guide between original and restricted pair
        a, b = rowsA[len(rowsA) - 1 - int(y0)] if False else (None, None)
    for i0 in (0, 2, 4):
        ro, rr = g(e, "1min", rowsA[i0][1]), g(e, "1min", rowsA[i0 + 1][1])
        ax.plot([ro.f1_mean, rr.f1_mean], [ypos[i0], ypos[i0 + 1]], color=COL["restricted"], lw=0.8, zorder=0)
    ax.set_xlim(0, 1.02); ax.set_ylim(-0.6, len(rowsA) - 0.4); ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_title(EXPLAB[e], loc="left", fontsize=9, pad=4)
    ax.set_xlabel("Participant-mean macro-F$_1$ (RF, 1 min)")
    ax.axvline(0.100 if e == "E1" else 0.167, color=COL["neutral"], lw=0.7, ls=(0, (1, 2)))
    ax.grid(axis="y", color=COL["guide"], lw=0.5); ax.set_axisbelow(True)
    ax.set_yticks(ypos); ax.set_yticklabels([r[0] for r in rowsA] if e == "E1" else [])
    ax.tick_params(axis="y", length=0)
    for sp in ("left",): ax.spines[sp].set_visible(False)
fig.text(0.008, 0.965, "A", fontsize=11, fontweight="bold", va="top")

# ---- Panel B: restricted - original, paired mean difference by duration (saved R2 contrasts; orientation A=original, B=restricted -> sign flipped)
R2 = C[C.family == "R2"].copy()
R2["sensor"] = R2.B.str.extract(r"restricted_(Full|No-ACC|ACC-only)")[0]
x = np.arange(6); off = {"Full": -0.1, "ACC-only": 0.0, "No-ACC": 0.1}
axB = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
for ax, e in zip(axB, ["E1", "E2"]):
    for s in SENSORS3:
        d = R2[(R2.experiment == e) & (R2.sensor == s)].set_index("window_A").loc[WINDOWS]
        diff, lo, hi = -d.mean_diff_f1, -d.ci_high, -d.ci_low
        ax.errorbar(x + off[s], diff, yerr=[diff - lo, hi - diff], color=COL[s], ls=LS[s], lw=0.9, marker=MK[s], ms=3.4, mfc="white", mec=COL[s],
                    mew=1.0, elinewidth=0.7, capsize=1.5)
        for w, dd, l, h, ph in zip(WINDOWS, diff, lo, hi, d.p_sign_holm):
            src.append(dict(panel="B", experiment=e, window=w, representation=f"restricted-minus-original {s}", f1_mean=dd, ci_low=l, ci_high=h, holm_p_sign=ph))
    ax.axhline(0, color=COL["neutral"], lw=0.7); ax.set_ylim(-0.4, 0.4); ax.set_xlim(-0.5, 5.5)
    ax.set_xticks(x); ax.set_xticklabels(WLAB, fontsize=7.5)
    ax.set_xlabel("Observation duration")
    if e == "E1": ax.set_ylabel("Restricted − original\nparticipant-mean macro-F$_1$")
    else: ax.set_yticklabels([])
fig.text(0.008, 0.49, "B", fontsize=11, fontweight="bold", va="top")
for ax,e in zip(axB,["E1","E2"]): ax.set_title(f"{e}: restricted − original, paired mean difference (95% participant-bootstrap interval)" if False else EXPLAB[e], loc="left", fontsize=9, pad=4)
hs = [Line2D([], [], color=COL[s], ls="none", marker=MK[s], ms=5, mfc=COL[s], label=l) for s, l in [("Full", "Full"), ("ACC-only", "ACC-only"), ("No-ACC", "No-ACC"), ("ACC-simple", "ACC-simple")]]
hs += [Line2D([], [], color="k", ls="none", marker="o", ms=5, mfc="k", label="Original features"),
       Line2D([], [], color="k", ls="none", marker="o", ms=5, mfc="white", label="Restricted features"),
       Line2D([], [], color=COL["neutral"], ls=(0, (1, 2)), label="Majority-class reference")]
fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.6, -0.005), columnspacing=1.6, handletextpad=0.4, fontsize=8)
save_all(fig, "Figure3_feature_robustness"); plt.close(fig)
pd.DataFrame(src).to_csv(DATA / "figure3_source.csv", index=False)

# ---- Supplementary S2: complete original vs restricted across durations, 3 sensors x E1/E2
fig, axs = plt.subplots(3, 2, figsize=(DOUBLE, 150 * MM), sharex=True, sharey=True)
rows = []
for i, s in enumerate(SENSORS3):
    for j, e in enumerate(["E1", "E2"]):
        ax = axs[i, j]
        o = rf[(rf.experiment == e) & (rf.sensor == s)].set_index("window").loc[WINDOWS]
        r = rf[(rf.experiment == e) & (rf.sensor == f"restricted_{s}")].set_index("window").loc[WINDOWS]
        for d, filled, ls, nm in [(o, True, "-", "Original"), (r, False, (0, (2, 1.5)), "Restricted")]:
            ax.errorbar(x + (-0.05 if filled else 0.05), d.f1_mean, yerr=[d.f1_mean - d.ci_low, d.ci_high - d.f1_mean], color=COL[s], ls=ls, lw=1.0,
                        marker=MK[s], ms=3.6, mfc=COL[s] if filled else "white", mec=COL[s], mew=1.0, elinewidth=0.7, capsize=1.5)
            for w in WINDOWS: rows.append(dict(experiment=e, sensor=s, representation=nm, window=w, f1_mean=d.loc[w].f1_mean, ci_low=d.loc[w].ci_low, ci_high=d.loc[w].ci_high, configuration_id=d.loc[w].configuration_id))
        ax.axvspan(0.55, 1.45, color=COL["guide"], alpha=0.7, lw=0, zorder=0)
        ax.set_ylim(0, 1); ax.set_xlim(-0.5, 5.5); ax.set_xticks(x); ax.set_xticklabels(WLAB)
        if i == 0: ax.set_title(EXPLAB[e], loc="left", fontsize=9)
        if j == 0: ax.set_ylabel(f"{s}\nmacro-F$_1$")
        if i == 2: ax.set_xlabel("Observation duration")
        panel_label(ax, "ABCDEF"[2 * i + j], x=-0.02 if j else -0.17, y=1.04)
hs2 = [Line2D([], [], color="k", marker="o", ms=4, mfc="k", ls="-", label="Original features (solid, filled)"),
       Line2D([], [], color="k", marker="o", ms=4, mfc="white", ls=(0, (2, 1.5)), label="Restricted elementary features (dashed, open)")]
fig.legend(handles=hs2, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.005))
fig.subplots_adjust(left=0.12, right=0.99, top=0.95, bottom=0.1, hspace=0.2, wspace=0.07)
save_all(fig, "FigureS2_original_vs_restricted_all_durations", supp=True); plt.close(fig)
pd.DataFrame(rows).to_csv(DATA / "figureS2_source.csv", index=False)
print("ok")
