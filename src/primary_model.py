"""
primary_model.py
Primary model: from-scratch CNN, patient-level 5-fold CV.

Usage examples:
  python primary_model.py --data data --threads 4 --folds 0 --name experiment_1             # quick first iteration: fold 0 only
  python primary_model.py --data data --threads 4 --folds 0 1 2 3 4 --epochs 40 --lr 5e-4 --dropout 0.4 --name experiment_2
  python primary_model.py --data data --threads 4 --folds 0 --blocks 1 --img_size 96 --name fast_test     # lighter/faster CPU variant
"""
import os, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, accuracy_score, confusion_matrix, roc_curve, precision_recall_curve)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--out", default=None)
ap.add_argument("--threads", type=int, default=4, help="use the same value as baseline.py (both run on CPU)")
ap.add_argument("--name", default="", help="optional label put at the start of the tag, e.g. experiment_1")
ap.add_argument("--folds", type=int, nargs="+", default=[0]); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--weight_decay", type=float, default=1e-2); ap.add_argument("--dropout", type=float, default=0.3)
ap.add_argument("--blocks", type=int, default=2, choices=[1, 2], help="residual blocks per stage")
ap.add_argument("--img_size", type=int, default=128, help="resize crops (128 = original); smaller is faster on CPU")
ap.add_argument("--patience", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--min_epochs", type=int, default=15, help="no early stopping / best-checkpoint selection before this epoch")
ap.add_argument("--pct_start", type=float, default=0.15, help="fraction of training spent warming up the LR (OneCycle)")
ap.add_argument("--overwrite", action="store_true")
a = ap.parse_args()

fold_str = "all" if sorted(a.folds) == [0, 1, 2, 3, 4] else "f" + "".join(map(str, sorted(a.folds)))
auto = f"cnn_ep{a.epochs}_bs{a.bs}_lr{a.lr:g}_wd{a.weight_decay:g}_drop{a.dropout:g}_blk{a.blocks}_img{a.img_size}_pct{a.pct_start:g}_minep{a.min_epochs}_seed{a.seed}_{fold_str}"
TAG = f"{a.name}_{auto}" if a.name else auto
OUT = a.out or os.path.join(a.data, "primary_runs"); os.makedirs(OUT, exist_ok=True)
P = lambda stem, ext: os.path.join(OUT, f"{stem}_{TAG}.{ext}")
if os.path.exists(P("config", "json")) and not a.overwrite:
    raise SystemExit(f"Run '{TAG}' already exists in {OUT}. Change a setting / --name, or pass --overwrite.")
dev = "cpu"; torch.set_num_threads(a.threads)  
json.dump({"tag": TAG, "args": vars(a), "device": dev}, open(P("config", "json"), "w"), indent=1)
print("run tag:", TAG, "| device:", dev, "| threads:", a.threads)

X = np.load(f"{a.data}/X.npy"); m = pd.read_csv(f"{a.data}/meta.csv"); yi = m.label.values.astype(int); y = yi.astype(np.float32)
Xt = torch.tensor(X).permute(0, 3, 1, 2).contiguous()            # uint8 N,3,128,128
if a.img_size != 128:
    Xt = torch.cat([F.interpolate(Xt[i:i + 256].float(), size=a.img_size, mode="bilinear", antialias=True, align_corners=False).round().clamp(0, 255).byte()
                    for i in range(0, len(Xt), 256)])

def chan_stats(idx):  # per-channel mean/std in [0,1], computed from the training fold only
    s = torch.zeros(3, dtype=torch.float64); s2 = torch.zeros(3, dtype=torch.float64); n = 0
    for i in range(0, len(idx), 256):
        xb = Xt[idx[i:i + 256]].double() / 255; s += xb.sum((0, 2, 3)); s2 += (xb ** 2).sum((0, 2, 3)); n += xb.numel() / 3
    mu = s / n; return mu.float(), (s2 / n - mu ** 2).sqrt().float()

def augment(xb):
    """Batch augmentation on float [0,1] images: flips, 90-degree rotations, small shift+zoom, colour jitter, blur, noise."""
    B = xb.shape[0]
    if np.random.rand() < .5: xb = xb.flip(3)
    if np.random.rand() < .5: xb = xb.flip(2)
    xb = torch.rot90(xb, np.random.randint(4), (2, 3))
    s = torch.empty(B).uniform_(0.9, 1.1); t = torch.empty(B, 2).uniform_(-0.08, 0.08)          # zoom, shift
    ang = torch.empty(B).uniform_(0, 2 * np.pi)
    th = torch.zeros(B, 2, 3)
    th[:, 0, 0] = torch.cos(ang) / s; th[:, 0, 1] = -torch.sin(ang) / s
    th[:, 1, 0] = torch.sin(ang) / s; th[:, 1, 1] = torch.cos(ang) / s
    th[:, :, 2] = t
    xb = F.grid_sample(xb, F.affine_grid(th, list(xb.shape), align_corners=False), padding_mode="reflection", align_corners=False)
    xb = (xb * torch.empty(B, 1, 1, 1).uniform_(0.75, 1.25) * torch.empty(B, 3, 1, 1).uniform_(0.85, 1.15)).clamp(0, 1)  # brightness + per-channel colour shift
    if np.random.rand() < .3:                                                                    # mild blur
        k = torch.tensor([1., 2., 1.]); k = (k[:, None] * k[None]) / 16
        xb = F.conv2d(F.pad(xb, (1, 1, 1, 1), mode="reflect"), k.expand(3, 1, 3, 3).contiguous(), groups=3)
    if np.random.rand() < .3: xb = (xb + 0.02 * torch.randn_like(xb)).clamp(0, 1)                # noise
    return xb

class SE(nn.Module):
    def __init__(s, c, r=8):
        super().__init__(); s.fc = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c), nn.Sigmoid())
    def forward(s, x): return x * s.fc(x.mean((2, 3)))[:, :, None, None]

class Block(nn.Module):
    def __init__(s, cin, cout, stride):
        super().__init__()
        s.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); s.b1 = nn.BatchNorm2d(cout)
        s.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(cout); nn.init.zeros_(s.b2.weight); s.se = SE(cout)
        s.sk = nn.Identity() if (cin == cout and stride == 1) else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(s, x):
        o = F.relu(s.b1(s.c1(x))); o = s.se(s.b2(s.c2(o))); return F.relu(o + s.sk(x))

class CNN(nn.Module):
    """stem 32ch -> 4 stages (32,64,128,256 ch), each halves resolution, `blocks` SE-residual blocks per stage -> GAP -> dropout -> 1 logit.
    Input: float images in [0,1]; channel normalisation (training-fold mean/std) is stored inside the model."""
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
        return s.head(s.drop(s.stages(s.stem(x)).mean((2, 3)))).squeeze(1)   # logit; sigmoid lives in the loss / predict()

@torch.no_grad()
def predict(net, idx):
    net.eval(); out = []
    for i in range(0, len(idx), 256):
        xb = Xt[idx[i:i + 256]].float() / 255
        lo = net(xb) + net(xb.flip(3)) + net(xb.flip(2)) + net(torch.rot90(xb, 1, (2, 3)))   # light test-time augmentation
        out.append(torch.sigmoid(lo / 4))
    return torch.cat(out).numpy()

@torch.no_grad()
def val_loss(net, idx, pw):
    net.eval(); tot = 0
    for i in range(0, len(idx), 256):
        j = idx[i:i + 256]; tot += F.binary_cross_entropy_with_logits(net(Xt[j].float() / 255), torch.tensor(y[j]), pos_weight=pw, reduction="sum").item()
    return tot / len(idx)

def best_thr(yv, pv): ts = np.linspace(.05, .95, 91); return ts[np.argmax([f1_score(yv, (pv > t).astype(int), zero_division=0) for t in ts])]

def metrics(yt, pt, pr):
    tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
    return dict(auroc=roc_auc_score(yt, pt), auprc=average_precision_score(yt, pt), accuracy=accuracy_score(yt, pr),
                bal_acc=balanced_accuracy_score(yt, pr), precision_atyp=precision_score(yt, pr, zero_division=0),
                recall_atyp=recall_score(yt, pr, zero_division=0), f1_atyp=f1_score(yt, pr, zero_division=0),
                specificity_normal=tn / (tn + fp), tn=tn, fp=fp, fn=fn, tp=tp)

p = np.full(len(y), np.nan); pred = np.full(len(y), -1); thr_used = np.full(len(y), np.nan); rows = []
for k in sorted(a.folds):
    torch.manual_seed(a.seed + k); np.random.seed(a.seed + k)
    te = np.where(m.fold == k)[0]; trall = np.where(m.fold != k)[0]
    # ~15% of the training data held out for validation (grouped by patient/slide, stratified)
    sg = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=k)
    tr_i, va_i = next(sg.split(trall, yi[trall], groups=m.slide.values[trall])); tr, va = trall[tr_i], trall[va_i]
    pw = torch.tensor(float((1 - y[tr].mean()) / y[tr].mean()), dtype=torch.float32)   # class weight from this training fold
    mu, sd = chan_stats(tr); net = CNN(mu, sd, a.blocks, a.dropout)
    if k == sorted(a.folds)[0]: print("trainable parameters:", sum(q.numel() for q in net.parameters() if q.requires_grad))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, pct_start=a.pct_start, total_steps=a.epochs * int(np.ceil(len(tr) / a.bs)))
    hist = []; min_ep = min(a.min_epochs, a.epochs // 2); best_auc, best_state, best_ep = -1, None, min_ep
    for ep in range(a.epochs):
        t0 = time.time(); net.train(); perm = np.random.permutation(tr); tl = 0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            if len(b) < 2: sched.step(); continue                      # BatchNorm needs >1 sample
            xb = augment(Xt[b].float() / 255)
            loss = F.binary_cross_entropy_with_logits(net(xb), torch.tensor(y[b]), pos_weight=pw)   # weighted BCE
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(b)
        pv = predict(net, va); vauc = roc_auc_score(yi[va], pv); vl = val_loss(net, va, pw)
        hist.append(dict(epoch=ep, train_loss=tl / len(tr), val_loss=vl, val_auroc=vauc))
        print(f"fold{k} ep{ep:02d} train_loss {tl/len(tr):.3f} val_loss {vl:.3f} val_auroc {vauc:.3f} ({time.time()-t0:.0f}s)")
        if ep >= min_ep and vauc > best_auc: best_auc, best_ep, best_state = vauc, ep, {n: v.clone() for n, v in net.state_dict().items()}
        if ep >= min_ep and ep - best_ep >= a.patience: print("early stop"); break          # early stopping on validation AUROC
    net.load_state_dict(best_state); thr = best_thr(yi[va], predict(net, va))       # decision threshold from validation data only
    p[te] = predict(net, te); pred[te] = (p[te] > thr).astype(int); thr_used[te] = thr
    rows.append(dict(model="CNN", fold=k, n_test=len(te), thr=thr, best_epoch=best_ep, **metrics(yi[te], p[te], pred[te])))
    print(f"fold {k}: AUROC {rows[-1]['auroc']:.3f}  P_atyp {rows[-1]['precision_atyp']:.3f}  R_atyp {rows[-1]['recall_atyp']:.3f}  F1 {rows[-1]['f1_atyp']:.3f}")
    torch.save(best_state, P(f"cnn_model_fold{k}", "pt")); H = pd.DataFrame(hist); H.to_csv(P(f"history_fold{k}", "csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(H.train_loss, label="train"); ax[0].plot(H.val_loss, label="val"); ax[0].axvline(best_ep, color="gray", ls=":"); ax[0].set_title("weighted BCE loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(H.val_auroc); ax[1].axvline(best_ep, color="gray", ls=":"); ax[1].set_title("validation AUROC"); ax[1].set_xlabel("epoch")
    fig.suptitle(f"fold {k} | {TAG}", fontsize=6); plt.tight_layout(); plt.savefig(P(f"curves_fold{k}", "png"), dpi=120); plt.close()

# aggregate over the folds that were run 
ev = ~np.isnan(p); R = pd.DataFrame(rows); R.to_csv(P("metrics_per_fold", "csv"), index=False)
num = R.drop(columns=["model", "fold", "n_test", "tn", "fp", "fn", "tp", "best_epoch"])
S = pd.concat([num.mean().rename("mean"), num.std().rename("std")], axis=1).T      # std is NaN if only one fold was run
S.loc["pooled_evaluated_folds"] = pd.Series(metrics(yi[ev], p[ev], pred[ev])); S.to_csv(P("metrics_summary", "csv")); print(S.round(3).to_string())
print("majority-class accuracy would be", round(1 - y.mean(), 3), "(balanced acc 0.5, AUROC 0.5)")
for ds in ["MIDOG21", "TUPAC16"]:
    i = ev & (m.dataset == ds).values
    if len(np.unique(yi[i])) == 2: print(ds, "AUROC", round(roc_auc_score(yi[i], p[i]), 3))

pd.DataFrame({"file": m.file, "slide": m.slide, "dataset": m.dataset, "fold": m.fold, "label": yi, "prob_atypical": p, "threshold": thr_used, "pred": pred})[ev].to_csv(P("predictions", "csv"), index=False)

# confusion matrices (rows = true, cols = predicted; 0 = normal, 1 = atypical)
R[["fold", "tn", "fp", "fn", "tp"]].to_csv(P("confusion_matrices_per_fold", "csv"), index=False)
cmp_ = confusion_matrix(yi[ev], pred[ev], labels=[0, 1])
pd.DataFrame(cmp_, index=["true_normal", "true_atypical"], columns=["pred_normal", "pred_atypical"]).to_csv(P("confusion_matrix_pooled", "csv"))
def draw(ax, cm, title):
    rn = cm / cm.sum(1, keepdims=True); ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{cm[i,j]}\n({rn[i,j]:.0%})", ha="center", va="center", color="white" if rn[i, j] > .5 else "black")
    ax.set_xticks([0, 1], ["normal", "atypical"]); ax.set_yticks([0, 1], ["normal", "atypical"]); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
fig, ax = plt.subplots(figsize=(4.5, 4)); draw(ax, cmp_, "Pooled (unseen patients)"); plt.tight_layout(); plt.savefig(P("confusion_matrix_pooled", "png"), dpi=130); plt.close()
fig, ax = plt.subplots(1, len(rows), figsize=(3.6 * len(rows), 3.6), squeeze=False)
for c, r in enumerate(rows): draw(ax[0, c], confusion_matrix(yi[m.fold == r["fold"]], pred[m.fold == r["fold"]], labels=[0, 1]), f"fold {r['fold']}")
plt.tight_layout(); plt.savefig(P("confusion_matrices_per_fold", "png"), dpi=110); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
fp_, tp_, _ = roc_curve(yi[ev], p[ev]); ax[0].plot(fp_, tp_, label=f"AUROC={roc_auc_score(yi[ev], p[ev]):.2f}"); ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title("ROC (unseen patients)")
pr_, rc_, _ = precision_recall_curve(yi[ev], p[ev]); ax[1].plot(rc_, pr_, label=f"AUPRC={average_precision_score(yi[ev], p[ev]):.2f}"); ax[1].axhline(yi[ev].mean(), color="k", ls="--"); ax[1].set_title("Precision-Recall (atypical)")
ax[0].legend(); ax[1].legend(); fig.suptitle(TAG, fontsize=6); plt.tight_layout(); plt.savefig(P("roc_pr_curves", "png"), dpi=120); plt.close()

E = np.where(ev)[0]; pe, ye = p[E], yi[E]
idx = {"Atypical, correctly flagged": E[ye == 1][np.argsort(-pe[ye == 1])[:6]], "Normal, correctly cleared": E[ye == 0][np.argsort(pe[ye == 0])[:6]],
       "Atypical MISSED (lowest score)": E[ye == 1][np.argsort(pe[ye == 1])[:6]], "Normal FALSE ALARM (highest score)": E[ye == 0][np.argsort(-pe[ye == 0])[:6]]}
fig, ax = plt.subplots(4, 6, figsize=(12, 8.5))
for r_, (t, ii) in enumerate(idx.items()):
    for c_ in range(6):
        ax[r_, c_].axis("off")
        if c_ < len(ii): ax[r_, c_].imshow(X[ii[c_]]); ax[r_, c_].set_title(f"p={p[ii[c_]]:.2f}\n{m.expert1_label[ii[c_]][:14]}", fontsize=7)
    ax[r_, 0].text(-0.1, 0.5, t, transform=ax[r_, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
plt.tight_layout(); plt.savefig(P("qualitative", "png"), dpi=120); plt.close()

at = m.loc[E[ye == 1]].copy(); at["p"] = pe[ye == 1]; at["recalled"] = pred[E[ye == 1]]
sub = at.groupby("expert1_label").agg(count=("p", "size"), mean_prob=("p", "mean"), recall=("recalled", "mean")).sort_values("recall").round(3)
sub.to_csv(P("atypical_subtype_scores", "csv")); print(sub)
print("saved all outputs to", OUT)