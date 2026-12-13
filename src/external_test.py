"""
external_test.py
External test on AtNorM-Br and AtNorM-MD (never used for training, validation, tuning or model selection).
runs with frozen models. Nothing in this script trains or tunes anything: models are loaded, thresholds are the ones
already chosen on AMi-Br validation data, and every file written ends in the run tag.

Usage:
  python external_test.py --benchmark AMi-Br_Benchmark --amibr_X data/X.npy --threads 4 --name final \
    --cnn_models "data/primary_runs_2/cnn_model_fold*_experiment_2_*.pt" \
    --cnn_metrics "data/primary_runs_2/metrics_per_fold_experiment_2_*.csv" \
    --rf_models "data/baseline_runs/rf_model_fold*_experiment_1_*.joblib" \
    --rf_metrics "data/baseline_runs/metrics_per_fold_experiment_1_*.csv"

Primary system = ensemble (mean probability) of the five fold models; 
decision threshold = mean of the five per-fold validation-selected thresholds from metrics_per_fold. Each single fold model is also reported.
Outputs in <out>/ (default data/external_test), all ending in _<tag>:
  config, cleaning_report, metrics (ensemble + every fold model), bootstrap_ci, predictions_<dataset>,
  confusion_matrices_<dataset> (.png/.csv), roc_pr_<dataset>.png, qualitative_<dataset>.png
"""

import os, re, glob, json, hashlib, argparse, numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, accuracy_score, confusion_matrix, roc_curve, precision_recall_curve)

ap = argparse.ArgumentParser()
ap.add_argument("--benchmark", default="AMi-Br_Benchmark"); ap.add_argument("--datasets", nargs="+", default=["AtNorM-Br", "AtNorM-MD"])
ap.add_argument("--amibr_X", default="data/X.npy", help="AMi-Br training images, only used to drop any exact duplicates (leakage check)")
ap.add_argument("--cnn_models", default=None); ap.add_argument("--cnn_metrics", default=None)
ap.add_argument("--rf_models", default=None); ap.add_argument("--rf_metrics", default=None)
ap.add_argument("--blocks", type=int, default=2, help="residual blocks per stage of the trained CNN (experiment 2 used 2)")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--name", default="final"); ap.add_argument("--out", default="data/external_test")
ap.add_argument("--n_boot", type=int, default=1000); ap.add_argument("--overwrite", action="store_true")
a = ap.parse_args()
assert a.cnn_models or a.rf_models, "give --cnn_models and/or --rf_models"
TAG = a.name; os.makedirs(a.out, exist_ok=True)
P = lambda stem, ext: os.path.join(a.out, f"{stem}_{TAG}.{ext}")
if os.path.exists(P("config", "json")) and not a.overwrite:
    raise SystemExit(f"External-test run '{TAG}' already exists in {a.out}. This test is meant to be run once; use --overwrite only for a bug fix.")

fold_of = lambda path: int(re.search(r"fold(\d+)", os.path.basename(path)).group(1))
def find_models(pattern, metrics_pattern):
    paths = sorted(glob.glob(pattern), key=fold_of); assert paths, f"no files match {pattern}"
    mf = glob.glob(metrics_pattern); assert len(mf) == 1, f"expected exactly one metrics file for {metrics_pattern}, found {mf}"
    thr = pd.read_csv(mf[0]).set_index("fold").thr  # per-fold thresholds chosen on AMi-Br validation/OOB data only
    return paths, [float(thr[fold_of(p)]) for p in paths]

# data loading + cleaning (same rules as data_processing.py)

train_hashes = set()
if a.amibr_X and os.path.exists(a.amibr_X):
    for im in np.load(a.amibr_X): train_hashes.add(hashlib.md5(cv2.cvtColor(im, cv2.COLOR_RGB2BGR).tobytes()).hexdigest())
    print("AMi-Br training images hashed for the leakage check:", len(train_hashes))
else: print("WARNING: --amibr_X not found, leakage check skipped")

def load_dataset(ds):
    rep = dict(dataset=ds); rows, imgs = [], []
    for cls, lab in [("Atypical", 1), ("Normal", 0)]:
        for f in sorted(os.listdir(os.path.join(a.benchmark, ds, cls))):
            if not f.lower().endswith(".png"): continue
            im = cv2.imread(os.path.join(a.benchmark, ds, cls, f))
            rows.append(dict(file=f, folder=cls, label=lab, ok=im is not None and im.shape == (128, 128, 3),
                             md5=hashlib.md5(im.tobytes()).hexdigest() if im is not None else None)); imgs.append(im)
    d = pd.DataFrame(rows); rep["raw"] = len(d); rep["raw_atypical"] = int(d.label.sum())
    keep = d.ok.values.copy(); rep["dropped_unreadable_or_wrong_size"] = int((~keep).sum())
    csv = os.path.join(a.benchmark, f"{ds}_expert_votes.csv")
    if os.path.exists(csv):  # AtNorM-MD ships the 5 expert votes: cross-check folder label vs majority vote
        c = pd.read_csv(csv).set_index("Filename").Majority; m = d.file.map(c)
        bad = (m.isna() | ((m == "Atypical") != (d.label == 1))).values & keep; rep["dropped_label_mismatch_or_no_csv_row"] = int(bad.sum()); keep &= ~bad
    leak = d.md5.isin(train_hashes).values & keep; rep["dropped_identical_to_AMiBr_training_image"] = int(leak.sum()); keep &= ~leak
    dd = d[keep]; g = dd.groupby("md5").label.nunique(); conflict = dd.md5.map(g) > 1
    rep["dropped_duplicate_groups_with_conflicting_labels"] = int(g.gt(1).sum()); rep["dropped_images_in_conflicting_groups"] = int(conflict.sum())
    dd = dd[~conflict]; first = ~dd.md5.duplicated(); rep["dropped_byte_identical_extra_copies"] = int((~first).sum()); dd = dd[first]
    X = np.stack([cv2.cvtColor(imgs[i], cv2.COLOR_BGR2RGB) for i in dd.index]) if len(dd) else np.zeros((0, 128, 128, 3), np.uint8); dd = dd.reset_index(drop=True)
    rep["final"] = len(dd); rep["final_atypical"] = int(dd.label.sum()); rep["final_atypical_rate"] = round(float(dd.label.mean()), 4) if len(dd) else None
    return X, dd[["file", "folder", "label"]], rep

# the two systems (inference only)

def cnn_probs(X, paths):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.set_num_threads(a.threads)
    class SE(nn.Module):
        def __init__(s, c, r=8):
            super().__init__(); s.fc = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c), nn.Sigmoid())
        def forward(s, x): return x * s.fc(x.mean((2, 3)))[:, :, None, None]
    class Block(nn.Module):
        def __init__(s, cin, cout, stride):
            super().__init__()
            s.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); s.b1 = nn.BatchNorm2d(cout)
            s.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(cout); s.se = SE(cout)
            s.sk = nn.Identity() if (cin == cout and stride == 1) else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        def forward(s, x):
            o = F.relu(s.b1(s.c1(x))); o = s.se(s.b2(s.c2(o))); return F.relu(o + s.sk(x))
    class CNN(nn.Module):
        def __init__(s, mean, std, blocks=2, drop=.3):
            super().__init__()
            s.register_buffer("mean", mean.view(1, 3, 1, 1)); s.register_buffer("std", std.view(1, 3, 1, 1))
            s.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
            ch = [32, 32, 64, 128, 256]; L = []
            for i in range(4):
                L.append(Block(ch[i], ch[i + 1], 2))
                for _ in range(blocks - 1): L.append(Block(ch[i + 1], ch[i + 1], 1))
            s.stages = nn.Sequential(*L); s.drop = nn.Dropout(drop); s.head = nn.Linear(256, 1)
        def forward(s, x):
            x = (x - s.mean) / s.std
            return s.head(s.drop(s.stages(s.stem(x)).mean((2, 3)))).squeeze(1)
    Xt = torch.tensor(X).permute(0, 3, 1, 2).contiguous(); out = []
    for pth in paths:
        net = CNN(torch.zeros(3), torch.ones(3), a.blocks); net.load_state_dict(torch.load(pth, map_location="cpu")); net.eval(); ps = []
        with torch.no_grad():
            for i in range(0, len(Xt), 256):
                xb = Xt[i:i + 256].float() / 255   # same test-time augmentation as primary_model.py predict()
                lo = net(xb) + net(xb.flip(3)) + net(xb.flip(2)) + net(torch.rot90(xb, 1, (2, 3))); ps.append(torch.sigmoid(lo / 4))
        out.append(torch.cat(ps).numpy()); print("  CNN model", os.path.basename(pth), "done")
    return np.stack(out)

def feats(im):  # identical to baseline_classical.py
    from skimage.feature import hog, local_binary_pattern
    from skimage.measure import label as cc, regionprops
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY); hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    f = [*im.reshape(-1, 3).mean(0), *im.reshape(-1, 3).std(0), *hsv.reshape(-1, 3).mean(0), *hsv.reshape(-1, 3).std(0)]
    c = g[32:96, 32:96]; _, mask = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    lab = cc(mask > 0); props = [p for p in regionprops(lab) if p.area > 30]
    near = sorted(props, key=lambda p: (p.centroid[0] - 64) ** 2 + (p.centroid[1] - 64) ** 2)
    if near:
        p = near[0]; f += [p.area, p.eccentricity, p.solidity, p.extent, p.perimeter ** 2 / (4 * np.pi * p.area + 1e-6),
                           p.axis_major_length, p.axis_minor_length, len(props), sum(q.area for q in props) / mask.size]
    else: f += [0] * 9
    f += list(np.histogram(c, bins=8, range=(0, 255))[0] / c.size)
    f += list(hog(cv2.resize(g, (64, 64)), orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1)))
    lbp = local_binary_pattern(g, 8, 1, "uniform"); f += list(np.histogram(lbp, bins=10, range=(0, 10))[0] / lbp.size)
    return f

def rf_probs(X, paths):
    import joblib
    Fm = np.array([feats(i) for i in X]); return np.stack([joblib.load(p).predict_proba(Fm)[:, 1] for p in paths])

# metrics

def metrics(yt, pt, pr):
    tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
    return dict(auroc=roc_auc_score(yt, pt), auprc=average_precision_score(yt, pt), accuracy=accuracy_score(yt, pr),
                bal_acc=balanced_accuracy_score(yt, pr), precision_atyp=precision_score(yt, pr, zero_division=0),
                recall_atyp=recall_score(yt, pr, zero_division=0), f1_atyp=f1_score(yt, pr, zero_division=0),
                specificity_normal=tn / (tn + fp), tn=tn, fp=fp, fn=fn, tp=tp)

def bootstrap(yt, pt, thr, n):  # 95% percentile CI, resampling images (AtNorM has no patient/slide IDs)
    rng = np.random.default_rng(0); r = []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].min() == yt[i].max(): continue
        pr = (pt[i] > thr).astype(int)
        r.append([roc_auc_score(yt[i], pt[i]), average_precision_score(yt[i], pt[i]), balanced_accuracy_score(yt[i], pr),
                  precision_score(yt[i], pr, zero_division=0), recall_score(yt[i], pr, zero_division=0), f1_score(yt[i], pr, zero_division=0)])
    r = np.array(r); lo, hi = np.percentile(r, [2.5, 97.5], axis=0)
    return {f"{k}_{s}": v for k, l, h in zip(["auroc", "auprc", "bal_acc", "precision_atyp", "recall_atyp", "f1_atyp"], lo, hi) for s, v in [("ci_lo", l), ("ci_hi", h)]}

def draw_cm(ax, cm, title):
    rn = cm / cm.sum(1, keepdims=True); ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{cm[i,j]}\n({rn[i,j]:.0%})", ha="center", va="center", color="white" if rn[i, j] > .5 else "black")
    ax.set_xticks([0, 1], ["normal", "atypical"]); ax.set_yticks([0, 1], ["normal", "atypical"]); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)

# run

systems = {}
if a.cnn_models: systems["CNN"] = (*find_models(a.cnn_models, a.cnn_metrics), cnn_probs)
if a.rf_models: systems["RandomForest"] = (*find_models(a.rf_models, a.rf_metrics), rf_probs)
json.dump({"tag": TAG, "args": vars(a), "models": {k: v[0] for k, v in systems.items()}, "thresholds_per_model": {k: v[1] for k, v in systems.items()},
           "ensemble_threshold": {k: float(np.mean(v[1])) for k, v in systems.items()}}, open(P("config", "json"), "w"), indent=1)
M, CI, REP = [], [], []
for ds in a.datasets:
    X, meta, rep = load_dataset(ds); REP.append(rep); print("\n==", ds, rep)
    if len(meta) == 0: print("  nothing left after cleaning, skipping"); continue
    y = meta.label.values; pred_df = meta.copy(); probs = {}
    for sname, (paths, thrs, fn) in systems.items():
        print(" system:", sname); Pm = fn(X, paths); pe = Pm.mean(0); te = float(np.mean(thrs)); probs[sname] = (pe, te)
        pred_df[f"prob_{sname}"] = pe; pred_df[f"pred_{sname}"] = (pe > te).astype(int)
        M.append(dict(dataset=ds, system=sname, model="ensemble", n=len(y), n_atypical=int(y.sum()), prevalence=y.mean(), thr=te, **metrics(y, pe, (pe > te).astype(int))))
        for k, (pk, tk) in enumerate(zip(Pm, thrs)):
            M.append(dict(dataset=ds, system=sname, model=f"fold{fold_of(paths[k])}", n=len(y), n_atypical=int(y.sum()), prevalence=y.mean(), thr=tk, **metrics(y, pk, (pk > tk).astype(int))))
        CI.append(dict(dataset=ds, system=sname, model="ensemble", n_boot=a.n_boot, **bootstrap(y, pe, te, a.n_boot)))
    pred_df.to_csv(P(f"predictions_{ds}", "csv"), index=False)

    # confusion matrices (ensemble)
    fig, ax = plt.subplots(1, len(probs), figsize=(4.3 * len(probs), 4), squeeze=False); cmd = {}
    for c, (sname, (pe, te)) in enumerate(probs.items()):
        cm = confusion_matrix(y, (pe > te).astype(int), labels=[0, 1]); cmd[sname] = cm; draw_cm(ax[0, c], cm, f"{sname} on {ds} (thr={te:.2f})")
        pd.DataFrame(cm, index=["true_normal", "true_atypical"], columns=["pred_normal", "pred_atypical"]).to_csv(P(f"confusion_matrix_{sname}_{ds}", "csv"))
    plt.tight_layout(); plt.savefig(P(f"confusion_matrices_{ds}", "png"), dpi=120); plt.close()

    # ROC / PR
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for sname, (pe, te) in probs.items():
        fp_, tp_, _ = roc_curve(y, pe); ax[0].plot(fp_, tp_, label=f"{sname} AUROC={roc_auc_score(y, pe):.2f}")
        pr_, rc_, _ = precision_recall_curve(y, pe); ax[1].plot(rc_, pr_, label=f"{sname} AUPRC={average_precision_score(y, pe):.2f}")
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title(f"ROC, {ds}"); ax[1].axhline(y.mean(), color="k", ls="--"); ax[1].set_title(f"Precision-Recall (atypical), {ds}")
    ax[0].legend(); ax[1].legend(); plt.tight_layout(); plt.savefig(P(f"roc_pr_{ds}", "png"), dpi=120); plt.close()

    # qualitative (primary system)
    sname = "CNN" if "CNN" in probs else "RandomForest"; pe = probs[sname][0]
    sel = {"Atypical, correctly flagged": np.where(y == 1)[0][np.argsort(-pe[y == 1])[:6]], "Normal, correctly cleared": np.where(y == 0)[0][np.argsort(pe[y == 0])[:6]],
           "Atypical MISSED (lowest score)": np.where(y == 1)[0][np.argsort(pe[y == 1])[:6]], "Normal FALSE ALARM (highest score)": np.where(y == 0)[0][np.argsort(-pe[y == 0])[:6]]}
    fig, ax = plt.subplots(4, 6, figsize=(12, 8.5))
    for r_, (t, ii) in enumerate(sel.items()):
        for c_ in range(6):
            ax[r_, c_].axis("off")
            if c_ < len(ii): ax[r_, c_].imshow(X[ii[c_]]); ax[r_, c_].set_title(f"p={pe[ii[c_]]:.2f}\n{meta.file[ii[c_]]}", fontsize=7)
        ax[r_, 0].text(-0.1, 0.5, t, transform=ax[r_, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    plt.suptitle(f"{sname} on {ds}", fontsize=9); plt.tight_layout(); plt.savefig(P(f"qualitative_{ds}", "png"), dpi=120); plt.close()

pd.DataFrame(REP).to_csv(P("cleaning_report", "csv"), index=False)
R = pd.DataFrame(M); R.to_csv(P("metrics", "csv"), index=False); pd.DataFrame(CI).to_csv(P("bootstrap_ci", "csv"), index=False)
if R.empty: raise SystemExit("No results: every dataset was empty after cleaning.")
pd.set_option("display.width", 250)
print("\n=== ensemble results ==="); print(R[R.model == "ensemble"].drop(columns=["model", "tn", "fp", "fn", "tp"]).round(3).to_string(index=False))
print("\n=== single fold models: mean +/- std over the 5 models ===")
print(R[R.model != "ensemble"].groupby(["dataset", "system"])[["auroc", "auprc", "bal_acc", "precision_atyp", "recall_atyp", "f1_atyp"]].agg(["mean", "std"]).round(3).to_string())
print("\n=== bootstrap 95% CI (ensemble) ==="); print(pd.DataFrame(CI)[["dataset", "system", "auroc_ci_lo", "auroc_ci_hi", "auprc_ci_lo", "auprc_ci_hi", "bal_acc_ci_lo", "bal_acc_ci_hi"]].round(3).to_string(index=False))
print("\nsaved all outputs to", a.out)
