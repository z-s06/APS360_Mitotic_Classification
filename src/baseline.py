"""
baseline.py
Baseline: hand-crafted features + Random Forest, 5-fold patient-level CV.

Usage examples:
  python baseline.py --data data --threads 4                                  # defaults
  python baseline.py --data data --threads 4 --n_estimators 1000 --min_samples_leaf 5 --name experiment_2
"""
import os, json, argparse, joblib, numpy as np, pandas as pd, cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.feature import hog, local_binary_pattern
from skimage.measure import label as cc, regionprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, accuracy_score, confusion_matrix, roc_curve, precision_recall_curve)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--out", default=None)
ap.add_argument("--threads", type=int, default=4, help="use the same value as train_nn.py (both run on CPU)")
ap.add_argument("--name", default="", help="optional label put at the start of the tag, e.g. experiment_1")
ap.add_argument("--features", default=None, help="path to a saved feature matrix .npy to reuse instead of re-extracting")
ap.add_argument("--n_estimators", type=int, default=500); ap.add_argument("--min_samples_leaf", type=int, default=3)
ap.add_argument("--max_depth", type=int, default=None); ap.add_argument("--max_features", default="sqrt", help="sqrt, log2, or a float like 0.3")
ap.add_argument("--class_weight", default="balanced_subsample", choices=["balanced_subsample", "balanced", "none"])
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--overwrite", action="store_true")
args = ap.parse_args()

mf = args.max_features if args.max_features in ("sqrt", "log2") else float(args.max_features)
cw = None if args.class_weight == "none" else args.class_weight
auto = f"rf_n{args.n_estimators}_leaf{args.min_samples_leaf}_depth{args.max_depth}_mf{args.max_features}_cw{args.class_weight}_seed{args.seed}"
TAG = f"{args.name}_{auto}" if args.name else auto
OUT = args.out or os.path.join(args.data, "baseline_runs"); os.makedirs(OUT, exist_ok=True)
P = lambda stem, ext: os.path.join(OUT, f"{stem}_{TAG}.{ext}")
if os.path.exists(P("metrics_summary", "csv")) and not args.overwrite:
    raise SystemExit(f"Run '{TAG}' already exists in {OUT}. Change a setting / --name, or pass --overwrite.")
print("run tag:", TAG)

X = np.load(f"{args.data}/X.npy"); m = pd.read_csv(f"{args.data}/meta.csv"); y = m.label.values

def feats(im):
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY); hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    f = [*im.reshape(-1,3).mean(0), *im.reshape(-1,3).std(0), *hsv.reshape(-1,3).mean(0), *hsv.reshape(-1,3).std(0)]
    # chromatin blob: darkest region closest to the centre -> shape descriptors
    c = g[32:96, 32:96]; _, mask = cv2.threshold(cv2.GaussianBlur(g,(5,5),0),0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    lab = cc(mask > 0); props = [p for p in regionprops(lab) if p.area > 30]
    near = sorted(props, key=lambda p: (p.centroid[0]-64)**2 + (p.centroid[1]-64)**2)
    if near:
        p = near[0]; f += [p.area, p.eccentricity, p.solidity, p.extent, p.perimeter**2/(4*np.pi*p.area+1e-6),
                           p.major_axis_length, p.minor_axis_length, len(props), sum(q.area for q in props)/mask.size]
    else: f += [0]*9
    f += list(np.histogram(c, bins=8, range=(0,255))[0]/c.size)
    f += list(hog(cv2.resize(g,(64,64)), orientations=8, pixels_per_cell=(16,16), cells_per_block=(1,1)))
    lbp = local_binary_pattern(g, 8, 1, "uniform"); f += list(np.histogram(lbp, bins=10, range=(0,10))[0]/lbp.size)
    return f

if args.features:
    F = np.load(args.features); print("loaded features:", F.shape, "from", args.features)
else:
    F = np.array([feats(i) for i in X]); print("extracted features:", F.shape)
assert len(F) == len(y), "feature matrix rows must match meta.csv rows"
np.save(P("feature_matrix_F", "npy"), F)           # rows are in the same order as meta.csv

def metrics(yt, pt, pr):
    tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
    return dict(auroc=roc_auc_score(yt, pt), auprc=average_precision_score(yt, pt), accuracy=accuracy_score(yt, pr),
                bal_acc=balanced_accuracy_score(yt, pr), precision_atyp=precision_score(yt, pr, zero_division=0),
                recall_atyp=recall_score(yt, pr, zero_division=0), f1_atyp=f1_score(yt, pr, zero_division=0),
                specificity_normal=tn / (tn + fp), tn=tn, fp=fp, fn=fn, tp=tp)

p = np.zeros(len(y)); pred = np.zeros(len(y), int); thr_used = np.zeros(len(y)); rows = []
for k in range(5):
    tr, te = (m.fold != k).values, (m.fold == k).values
    clf = RandomForestClassifier(args.n_estimators, class_weight=cw, min_samples_leaf=args.min_samples_leaf, max_depth=args.max_depth,
                                 max_features=mf, oob_score=True, n_jobs=args.threads, random_state=args.seed).fit(F[tr], y[tr])
    p[te] = clf.predict_proba(F[te])[:, 1]
    # decision threshold chosen on training-fold out-of-bag scores only (no test leakage)
    o = clf.oob_decision_function_[:, 1]; ts = np.linspace(0.05, 0.8, 76)
    thr = ts[np.argmax([f1_score(y[tr], (o > t).astype(int)) for t in ts])]
    pred[te] = (p[te] > thr).astype(int); thr_used[te] = thr
    rows.append(dict(model="RandomForest", fold=k, n_test=int(te.sum()), thr=thr, **metrics(y[te], p[te], pred[te])))
    joblib.dump(clf, P(f"rf_model_fold{k}", "joblib"), compress=3)
    print(f"fold {k}: AUROC {rows[-1]['auroc']:.3f}  P_atyp {rows[-1]['precision_atyp']:.3f}  R_atyp {rows[-1]['recall_atyp']:.3f}  F1 {rows[-1]['f1_atyp']:.3f}")

R = pd.DataFrame(rows); R.to_csv(P("metrics_per_fold", "csv"), index=False)
num = R.drop(columns=["model", "fold", "n_test", "tn", "fp", "fn", "tp"])
S = pd.concat([num.mean().rename("mean"), num.std().rename("std")], axis=1).T
pooled = metrics(y, p, pred); S.loc["pooled_all_folds"] = pd.Series(pooled)   # pooled = all out-of-fold predictions together
S.to_csv(P("metrics_summary", "csv")); print(S.round(3).to_string())
print("majority-class accuracy would be", round(1 - y.mean(), 3), "(balanced acc 0.5, AUROC 0.5)")
for ds in ["MIDOG21", "TUPAC16"]:
    i = (m.dataset == ds).values; print(ds, "AUROC", round(roc_auc_score(y[i], p[i]), 3))

pd.DataFrame({"file": m.file, "slide": m.slide, "dataset": m.dataset, "fold": m.fold, "label": y, "prob_atypical": p,
              "threshold": thr_used, "pred": pred}).to_csv(P("predictions", "csv"), index=False)

# confusion matrices (rows = true, cols = predicted; 0 = normal, 1 = atypical)
cm_f = R[["fold", "tn", "fp", "fn", "tp"]]; cm_f.to_csv(P("confusion_matrices_per_fold", "csv"), index=False)
cmp_ = confusion_matrix(y, pred, labels=[0, 1])
pd.DataFrame(cmp_, index=["true_normal", "true_atypical"], columns=["pred_normal", "pred_atypical"]).to_csv(P("confusion_matrix_pooled", "csv"))
def draw(ax, cm, title):
    rn = cm / cm.sum(1, keepdims=True); ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{cm[i,j]}\n({rn[i,j]:.0%})", ha="center", va="center", color="white" if rn[i,j] > .5 else "black")
    ax.set_xticks([0, 1], ["normal", "atypical"]); ax.set_yticks([0, 1], ["normal", "atypical"]); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
fig, ax = plt.subplots(figsize=(4.5, 4)); draw(ax, cmp_, "Pooled out-of-fold (unseen patients)"); plt.tight_layout(); plt.savefig(P("confusion_matrix_pooled", "png"), dpi=130); plt.close()
fig, ax = plt.subplots(1, 5, figsize=(18, 3.6))
for k in range(5): draw(ax[k], confusion_matrix(y[m.fold == k], pred[m.fold == k], labels=[0, 1]), f"fold {k}")
plt.tight_layout(); plt.savefig(P("confusion_matrices_per_fold", "png"), dpi=110); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
fp_, tp_, _ = roc_curve(y, p); ax[0].plot(fp_, tp_, label=f"AUROC={roc_auc_score(y,p):.2f}"); ax[0].plot([0,1],[0,1],"k--"); ax[0].set_title("ROC (out-of-fold, unseen patients)")
pr_, rc_, _ = precision_recall_curve(y, p); ax[1].plot(rc_, pr_, label=f"AUPRC={average_precision_score(y,p):.2f}"); ax[1].axhline(y.mean(), color="k", ls="--"); ax[1].set_title("Precision-Recall (atypical)")
ax[0].legend(); ax[1].legend(); fig.suptitle(TAG, fontsize=7); plt.tight_layout(); plt.savefig(P("curves", "png"), dpi=120); plt.close()

idx = {"Atypical, correctly flagged": np.where(y==1)[0][np.argsort(-p[y==1])[:6]], "Normal, correctly cleared": np.where(y==0)[0][np.argsort(p[y==0])[:6]],
       "Atypical MISSED (lowest score)": np.where(y==1)[0][np.argsort(p[y==1])[:6]], "Normal FALSE ALARM (highest score)": np.where(y==0)[0][np.argsort(-p[y==0])[:6]]}
fig, ax = plt.subplots(4, 6, figsize=(12, 8.5))
for r_, (t, ii) in enumerate(idx.items()):
    for c_, i in enumerate(ii):
        ax[r_, c_].imshow(X[i]); ax[r_, c_].axis("off"); ax[r_, c_].set_title(f"p={p[i]:.2f}\n{m.expert1_label[i][:14]}", fontsize=7)
    ax[r_, 0].text(-0.1, 0.5, t, transform=ax[r_, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
plt.tight_layout(); plt.savefig(P("qualitative", "png"), dpi=120); plt.close()

a = m[y == 1].copy(); a["p"] = p[y == 1]; a["recalled"] = pred[y == 1]
sub = a.groupby("expert1_label").agg(count=("p", "size"), mean_prob=("p", "mean"), recall=("recalled", "mean")).sort_values("recall").round(3)
sub.to_csv(P("atypical_subtype_scores", "csv")); print(sub)
json.dump({"tag": TAG, "args": vars(args), "n_features": int(F.shape[1]), "feature_file": args.features, "device": "cpu"}, open(P("config", "json"), "w"), indent=1)
print("saved all outputs to", OUT)