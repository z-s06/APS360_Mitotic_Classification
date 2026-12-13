"""
data_processing.py
Data processing. Matches crops <-> CSV, validates, dedups, builds patient-level folds.
Usage: python src/data_processing.py --repo AMi-Br --out data """

import argparse, os, hashlib, numpy as np, pandas as pd, cv2
from sklearn.model_selection import StratifiedGroupKFold

ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="AMi-Br"); ap.add_argument("--out", default="data")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

df = pd.read_csv(os.path.join(a.repo, "AMI-BR.csv"))
df["file"] = df.dataset + "_" + df.uid.astype(str) + ".png"

# the patches folder (atypical/ normal/) is itself the label by majority vote; cross-check against CSV
folder = {}
for cls in ["atypical", "normal"]:
    for f in os.listdir(os.path.join(a.repo, "patches", cls)): folder[f] = cls
df["folder"] = df.file.map(folder)
n0 = len(df)
df = df[df.folder.notna()].copy()  # drop CSV rows with no crop
df["label"] = (df.majority_atypical.astype(bool)).astype(int)  # majority vote of 3 experts
bad = df[(df.folder == "atypical") != (df.label == 1)]
print(f"rows {n0} -> {len(df)}; folder/CSV label mismatches: {len(bad)}"); df = df.drop(bad.index)

df = df.drop_duplicates(["slide", "x", "y"])  # same location = duplicate

# Load images. Drop unreadable, wrong-size, byte-identical duplicates
imgs, keep, seen = [], [], set()
for i, r in df.iterrows():
    p = os.path.join(a.repo, "patches", r.folder, r.file)
    im = cv2.imread(p)
    if im is None or im.shape != (128, 128, 3): continue
    h = hashlib.md5(im.tobytes()).hexdigest()
    if h in seen: continue
    seen.add(h); imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); keep.append(i)
df = df.loc[keep].reset_index(drop=True); X = np.stack(imgs)
print("final:", X.shape, "atypical:", int(df.label.sum()), "normal:", int((1-df.label).sum()), "slides:", df.slide.nunique())

# patient-level folds: all crops of one slide (one patient) stay in the same fold; stratified by label
df["fold"] = -1
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for k, (_, te) in enumerate(sgkf.split(X, df.label, groups=df.slide)): df.loc[te, "fold"] = k
print(df.groupby("fold").agg(n=("label", "size"), atyp=("label", "mean"), slides=("slide", "nunique")))
assert all(set(df[df.fold == k].slide).isdisjoint(set(df[df.fold != k].slide)) for k in range(5))  # no leakage
df[["file","slide","dataset","label","fold","expert1_label","expert2_label"]].to_csv(f"{a.out}/meta.csv", index=False)
np.save(f"{a.out}/X.npy", X); print("saved")
