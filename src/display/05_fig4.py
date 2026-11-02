"""Figure 4: participant-level and class-specific errors (from saved prediction ledgers)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from common import *
set_style()
cmap = LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#245A81"])
ERRC, OKC = "#3A4650", "#E5E9ED"

def ledger(e, w, s): return load_pred(f"main__{e}__{w}__{s}__rf")
def cm(P, e):
    cl = CLASSES[e]; M = np.zeros((len(cl), len(cl)), int)
    for i, t in enumerate(cl):
        for j, p in enumerate(cl): M[i, j] = int(((P.true_code == t) & (P.predicted_code == p)).sum())
    return M

fig = plt.figure(figsize=(DOUBLE, 160 * MM))
top = fig.add_gridspec(1, 4, left=0.07, right=0.99, top=0.90, bottom=0.44, wspace=0.12, width_ratios=[4, 4, 3, 3])
bot = fig.add_gridspec(1, 3, left=0.14, right=0.99, top=0.33, bottom=0.14, wspace=0.95)
src = []
for k, (e, s) in enumerate([("E1", "Full"), ("E1", "No-ACC"), ("E2", "Full"), ("E2", "No-ACC")]):
    ax = fig.add_subplot(top[0, k]); P = ledger(e, "1min", s); cl = CLASSES[e]
    subs = sorted(P.subject.unique()); n_err = 0
    for i, sb in enumerate(subs):
        for j, c in enumerate(cl):
            r = P[(P.subject == sb) & (P.true_code == c)]; assert len(r) == 1
            pr = int(r.predicted_code.iloc[0]); ok = pr == c
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=OKC if ok else ERRC, ec="white", lw=0.8))
            if not ok:
                ax.text(j, i, CLASSLET[pr], color="white", ha="center", va="center", fontsize=6.5, fontweight="bold" if False else "normal"); n_err += 1
            src.append(dict(experiment=e, sensor=s, subject=f"P{sb:02d}", true_class=CLASSNAME[c], predicted_class=CLASSNAME[pr], correct=ok))
    ax.set_xlim(-.5, len(cl) - .5); ax.set_ylim(len(subs) - .5, -.5)
    ax.set_xticks(range(len(cl))); ax.set_xticklabels([CLASSLET[c] for c in cl]); ax.xaxis.tick_top()
    ax.set_yticks(range(len(subs)))
    ax.set_yticklabels([f"P{sb:02d}" for sb in subs] if k == 0 else [], fontsize=6)
    ax.tick_params(length=0, labelsize=7)
    for sp in ax.spines.values(): sp.set_visible(False)
    npart = P.assign(w=P.true_code != P.predicted_code).groupby("subject").w.sum().gt(0).sum()
    ax.set_title(f"{e} · {s}\n{n_err} error{'s' if n_err!=1 else ''}, {npart} participant{'s' if npart!=1 else ''}", fontsize=7.5, pad=12)
fig.text(0.008, 0.97, "A", fontsize=11, fontweight="bold", va="top")
fig.text(0.07, 0.425, "Rows: held-out participants; columns: true condition (R Relaxation, P Physical, C Cognitive, E Emotional).\n"
         "Pale cell = correct; dark cell = misclassified, letter = predicted condition. One observation per participant per condition.", fontsize=6.8, va="top", color="#333")

def conf(ax, P, e, title, lab):
    M = cm(P, e); cl = CLASSES[e]; N = M / M.sum(1, keepdims=True)
    ax.imshow(N, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    for i in range(len(cl)):
        for j in range(len(cl)):
            ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=8, color="white" if N[i, j] > 0.55 else "#222")
            src.append(dict(panel=lab, experiment=e, true_class=CLASSNAME[cl[i]], predicted_class=CLASSNAME[cl[j]], count=int(M[i, j]), row_fraction=float(N[i, j])))
    ax.set_xticks(range(len(cl))); ax.set_xticklabels([CLASSNAME[c][:5] + "." if c == 6 else CLASSNAME[c][:5] for c in cl] if False else [CLASSLET[c] for c in cl])
    ax.set_yticks(range(len(cl))); ax.set_yticklabels([f"{CLASSNAME[c]} (n = {M[i].sum()})" for i, c in enumerate(cl)], fontsize=7)
    ax.set_xlabel("Predicted condition", fontsize=8, labelpad=2); ax.tick_params(length=0)
    ax.set_title(title, fontsize=7.8, pad=4)
    for sp in ax.spines.values(): sp.set_visible(False)
axs = [fig.add_subplot(bot[0, i]) for i in range(3)]
conf(axs[0], ledger("E1", "1min", "Full"), "E1", "E1 · Full · 1 min", "B")
conf(axs[1], ledger("E2", "1min", "Full"), "E2", "E2 · Full · 1 min", "B")
conf(axs[2], ledger("E2", "3min", "Full"), "E2", "E2 · Full · 3 min", "C")
fig.text(0.008, 0.40 - 0.0, "B", fontsize=11, fontweight="bold", va="top") if False else None
fig.text(0.008, 0.355, "B", fontsize=11, fontweight="bold", va="top")
fig.text(0.665, 0.355, "C", fontsize=11, fontweight="bold", va="top")
# colourbar
cax = fig.add_axes([0.38, 0.050, 0.25, 0.010]); sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=6.5, length=2)
cb.set_label("Row-normalised fraction (cell text = count)", fontsize=7, labelpad=1)
save_all(fig, "Figure4_participant_and_class_errors"); plt.close(fig)
pd.DataFrame(src).to_csv(DATA / "figure4_source.csv", index=False)
print("ok")
