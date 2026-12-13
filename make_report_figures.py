"""
make_report_figures.py
Builds two compact figures for the final report (nothing is trained or tuned here):
  1) external_roc_pr.png : ROC + precision-recall curves for CNN vs Random Forest on AtNorM-Br and AtNorM-MD
  2) data_examples.png   : random normal (top) / atypical (bottom) AMi-Br crops

Usage (from the project folder):
  python make_report_figures.py --pred_dir data/external_test --tag final --data data --out report_figs
"""
import os, argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument("--pred_dir", default="data/external_test"); ap.add_argument("--tag", default="final")
ap.add_argument("--data", default="data"); ap.add_argument("--out", default="report_figs")
ap.add_argument("--n_examples", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 6.3, "axes.linewidth": 0.6})

# ---------------------------------------------------------------- 1) external ROC / PR
DS = [("AtNorM-Br", "tab:blue"), ("AtNorM-MD", "tab:orange")]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
for ds, col in DS:
    d = pd.read_csv(os.path.join(a.pred_dir, f"predictions_{ds}_{a.tag}.csv")); y = d.label.values
    for sys_, col_p, ls, lw in [("CNN", "prob_CNN", "-", 1.6), ("RF", "prob_RandomForest", "--", 1.0)]:
        if col_p not in d: continue
        p = d[col_p].values
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{sys_}, {ds} (AUROC {roc_auc_score(y, p):.2f})")
        ax[1].plot(rc, pr, color=col, ls=ls, lw=lw, label=f"{sys_}, {ds} (AUPRC {average_precision_score(y, p):.2f})")
    ax[1].axhline(y.mean(), color=col, ls=":", lw=0.8)  # chance precision = atypical rate
ax[0].plot([0, 1], [0, 1], color="gray", ls=":", lw=0.8)
ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC (held-out datasets)")
ax[1].set_xlabel("Recall (atypical)"); ax[1].set_ylabel("Precision (atypical)"); ax[1].set_title("Precision-recall (held-out datasets)")
ax[0].legend(loc="lower right", frameon=False); ax[1].legend(loc="upper right", frameon=False)
for x in ax: x.set_xlim(0, 1); x.set_ylim(0, 1.02)
plt.tight_layout(pad=0.4); plt.savefig(os.path.join(a.out, "external_roc_pr.png"), dpi=300); plt.close()

# ---------------------------------------------------------------- 2) data examples
Xp, Mp = os.path.join(a.data, "X.npy"), os.path.join(a.data, "meta.csv")
if os.path.exists(Xp) and os.path.exists(Mp):
    X = np.load(Xp, mmap_mode="r"); m = pd.read_csv(Mp); rng = np.random.default_rng(a.seed); n = a.n_examples
    fig, ax = plt.subplots(2, n, figsize=(n * 0.95, 2 * 0.95 + 0.15))
    for r, (lab, name) in enumerate([(0, "normal"), (1, "atypical")]):
        for c, i in enumerate(rng.choice(np.where(m.label.values == lab)[0], n, replace=False)):
            ax[r, c].imshow(X[i]); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            for s in ax[r, c].spines.values(): s.set_visible(False)
        ax[r, 0].set_ylabel(name, fontsize=8)
    plt.tight_layout(pad=0.2, h_pad=0.2, w_pad=0.2); plt.savefig(os.path.join(a.out, "data_examples.png"), dpi=300); plt.close()
else:
    print("data/X.npy or meta.csv not found: skipped data_examples.png")
print("saved figures to", a.out)
