"""Figure 2 (RF duration x sensor, E1/E2) and Supplementary Figure S1 (LR, SVM, XGB)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *

set_style()
R = pd.read_csv(DATA / "all_configs_recomputed_from_ledgers.csv")
M = R[R.arm == "main"].copy()
REF = R[(R.arm == "reference") & (R.window == "1min")].set_index("experiment").f1_mean.to_dict()
OFF = {"Full": -0.07, "ACC-only": 0.0, "No-ACC": 0.07}
x = np.arange(6)

def curve(ax, exp, model, ms=3.6, lw=1.1):
    for s in SENSORS3:
        d = M[(M.experiment == exp) & (M.model == model) & (M.sensor == s)].set_index("window").loc[WINDOWS]
        xs = x + OFF[s]
        ax.errorbar(xs, d.f1_mean, yerr=[d.f1_mean - d.ci_low, d.ci_high - d.f1_mean], fmt="none", ecolor=COL[s],
                    elinewidth=0.7, capsize=1.6, capthick=0.7, alpha=0.9, zorder=2)
        ax.plot(xs, d.f1_mean, color=COL[s], ls=LS[s], lw=lw, marker=MK[s], ms=ms, mec=COL[s], mfc=COL[s], zorder=3)
    ax.axvspan(0.55, 1.45, color=COL["guide"], alpha=0.7, lw=0, zorder=0)
    ax.axhline(REF[exp], color=COL["neutral"], lw=0.7, ls=(0, (1, 2)), zorder=1)
    ax.set_xlim(-0.5, 5.5); ax.set_ylim(0, 1.0)
    ax.set_xticks(x); ax.set_xticklabels(WLAB)
    ax.set_yticks(np.arange(0, 1.01, 0.2))

def legend_handles():
    h = [Line2D([], [], color=COL[s], ls=LS[s], marker=MK[s], ms=4, lw=1.1, label=l)
         for s, l in [("Full", "Full (all 7 channels)"), ("ACC-only", "ACC-only (3 axes)"), ("No-ACC", "No-ACC (4 channels)")]]
    h.append(Line2D([], [], color=COL["neutral"], ls=(0, (1, 2)), lw=0.9, label="Majority-class reference"))
    return h

# ---------------- Figure 2 ----------------
fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 72 * MM), sharey=True)
for ax, exp, lab in zip(axs, ["E1", "E2"], "AB"):
    curve(ax, exp, "rf")
    ax.set_title(EXPLAB[exp], loc="left", fontsize=9, pad=5)
    ax.set_xlabel("Observation duration")
    panel_label(ax, lab, x=-0.13 if exp == "E1" else -0.09, y=1.08)
    ax.text(5.45, REF[exp] + 0.012, f"{REF[exp]:.3f}", color=COL["neutral"], fontsize=7, ha="right", va="bottom")
axs[0].set_ylabel("Participant-mean macro-F$_1$ (RF)")
fig.legend(handles=legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005), handlelength=2.8, columnspacing=1.8)
fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.30, wspace=0.07)
save_all(fig, "Figure2_duration_accelerometer_RF"); plt.close(fig)

# ---------------- Supplementary Figure S1 ----------------
models = [("logreg", "Logistic regression"), ("svm", "Support vector machine"), ("xgb", "XGBoost")]
fig, axs = plt.subplots(2, 3, figsize=(DOUBLE, 118 * MM), sharex=True, sharey=True)
k = 0
for i, exp in enumerate(["E1", "E2"]):
    for j, (m, mn) in enumerate(models):
        ax = axs[i, j]; curve(ax, exp, m, ms=3.2, lw=1.0)
        if i == 0: ax.set_title(mn, fontsize=9, pad=5)
        if j == 0: ax.set_ylabel(f"{exp}: participant-mean\nmacro-F$_1$")
        if i == 1: ax.set_xlabel("Observation duration")
        panel_label(ax, "ABCDEF"[k], x=-0.02 if j else -0.2, y=1.05); k += 1
fig.legend(handles=legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005), handlelength=2.8, columnspacing=1.8)
fig.subplots_adjust(left=0.085, right=0.99, top=0.93, bottom=0.17, wspace=0.07, hspace=0.12)
save_all(fig, "FigureS1_classifiers_duration_accelerometer", supp=True); plt.close(fig)

# source datasets
M[M.model.isin(["rf"])][["experiment", "window", "sensor", "model", "f1_mean", "ci_low", "ci_high", "f1_sd", "total_errors", "participants_with_errors", "configuration_id"]] \
  .to_csv(DATA / "figure2_source.csv", index=False)
M[~M.model.isin(["rf"])][["experiment", "window", "sensor", "model", "f1_mean", "ci_low", "ci_high", "f1_sd", "total_errors", "participants_with_errors", "configuration_id"]] \
  .to_csv(DATA / "figureS1_source.csv", index=False)
print("ok")
