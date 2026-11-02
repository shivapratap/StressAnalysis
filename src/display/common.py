"""Shared constants, palette and loaders for the Scientific Reports revision figure set.
No model is trained anywhere in this package; every value is read from corrected,
saved outputs (prediction ledgers / statistical CSVs)."""
from pathlib import Path
import numpy as np, pandas as pd

import os
ROOT = Path(__file__).resolve().parents[2]
INPUT = Path(os.environ['REVISED_INPUT'])
OUT = Path(os.environ['REVISED_OUTPUT'])
DATA, VAL, CAP = OUT / 'data', OUT / 'validation', OUT / 'captions'
S2 = S3 = INPUT / 'evaluations'
STAT = INPUT / 'statistics'
for d in [DATA, VAL, CAP, OUT/'supplementary', OUT/'final/pdf', OUT/'final/svg', OUT/'final/png']:
    d.mkdir(parents=True, exist_ok=True)

WINDOWS = ["30s", "1min", "2min", "3min", "4min", "5min"]
WLAB = ["30 s", "1 min", "2 min", "3 min", "4 min", "5 min"]
CLASSES = {"E1": [1, 2, 4, 6], "E2": [2, 4, 6]}
CLASSNAME = {1: "Relaxation", 2: "Physical", 4: "Cognitive", 6: "Emotional"}
CLASSLET = {1: "R", 2: "P", 4: "C", 6: "E"}

# ---- visual design system -------------------------------------------------
COL = {"Full": "#245A81", "ACC-only": "#159895", "No-ACC": "#D47736",
       "ACC-simple": "#8064A2", "restricted": "#7289A6",
       "neutral": "#777F87", "guide": "#E5E9ED"}
LS = {"Full": "-", "ACC-only": (0, (4, 2)), "No-ACC": (0, (5, 1.6, 1.2, 1.6)), "ACC-simple": (0, (1, 1.6))}
MK = {"Full": "o", "ACC-only": "s", "No-ACC": "^", "ACC-simple": "D"}
SENSORS3 = ["Full", "ACC-only", "No-ACC"]
EXPLAB = {"E1": "E1: four conditions", "E2": "E2: three active conditions"}

MM = 1 / 25.4
SINGLE, DOUBLE = 89 * MM, 183 * MM


def set_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.facecolor": "white",
        "axes.facecolor": "white", "figure.facecolor": "white",
        "legend.frameon": False, "axes.grid": False,
    })


def save_all(fig, name, supp=False):
    """Vector PDF + SVG + 300-dpi PNG."""
    if supp:
        base = OUT / "supplementary"
        for ext in ("pdf", "svg", "png"):
            fig.savefig(base / f"{name}.{ext}", bbox_inches=None)
    else:
        for ext in ("pdf", "svg", "png"):
            fig.savefig(OUT / "final" / ext / f"{name}.{ext}", bbox_inches=None)


def panel_label(ax, s, x=-0.02, y=1.04, **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="bottom", ha="right", **kw)


def subject_f1(pred, exp):
    """Participant fixed-class macro-F1 (zero-division -> 0), as in the frozen statistics code."""
    out = {}
    for s, g in pred.groupby("subject"):
        f = []
        for c in CLASSES[exp]:
            tp = int(((g.true_code == c) & (g.predicted_code == c)).sum())
            fp = int(((g.true_code != c) & (g.predicted_code == c)).sum())
            fn = int(((g.true_code == c) & (g.predicted_code != c)).sum())
            den = 2 * tp + fp + fn
            f.append(0.0 if den == 0 else 2 * tp / den)
        out[int(s)] = float(np.mean(f))
    return pd.Series(out).sort_index()


def boot_ci(scores, n_boot=1000, seed=0):
    """Replicates core_pipeline.bootstrap_ci: percentile, rng.choice, linear interpolation."""
    rng = np.random.default_rng(seed)
    sc = np.asarray(scores, float)
    m = rng.choice(sc, size=(n_boot, len(sc)), replace=True).mean(axis=1)
    return sc.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def cfg_dir(cid):
    for base in (S2, S3):
        if (base / cid).is_dir():
            return base / cid
    raise FileNotFoundError(cid)


def load_pred(cid):
    d = cfg_dir(cid)
    return pd.read_csv(d / "predictions.csv", usecols=["subject", "row_id", "original_row", "true_code",
                                                      "predicted_code", "experiment", "window", "model"])
