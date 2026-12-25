"""python train.py --data path/to/ptb-xl --model ResNet1D"""
import argparse, ast, json, numpy as np, pandas as pd, torch, wfdb
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from core import *

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--model", choices=MODELS, default="ResNet1D")
p.add_argument("--epochs", type=int, default=30)
a = p.parse_args()
torch.manual_seed(42); np.random.seed(42)
dev = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv(f"{a.data}/ptbxl_database.csv")
scp = pd.read_csv(f"{a.data}/scp_statements.csv", index_col=0)
sup = scp[scp.diagnostic == 1].diagnostic_class.to_dict()
df["y"] = df.scp_codes.apply(lambda s: {sup[k] for k in ast.literal_eval(s) if k in sup})
df = df[df.y.map(len) > 0]
load = lambda f: preprocess(np.nan_to_num(wfdb.rdsamp(f"{a.data}/{f}")[0]))
train = df[df.strat_fold <= 8]
sample = np.concatenate([load(f) for f in train.filename_hr.sample(1000, random_state=42)])
mean, std = sample.mean(0), sample.std(0) + 1e-8

class PTB(Dataset):
    def __init__(self, d): self.d = d
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        x = (load(r.filename_hr) - mean) / std
        return torch.from_numpy(x.T.copy()), torch.tensor([float(c in r.y) for c in CLASSES])

dl = lambda d, s=False: DataLoader(PTB(d), 64, shuffle=s, num_workers=2)
tr, va, te = dl(train, True), dl(df[df.strat_fold == 9]), dl(df[df.strat_fold == 10])
model = MODELS[a.model]().to(dev)
opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
lossf = torch.nn.BCEWithLogitsLoss()

@torch.no_grad()
def predict(loader):
    model.eval()
    out = [(torch.sigmoid(model(x.to(dev))).cpu(), y) for x, y in loader]
    return [torch.cat(v).numpy() for v in zip(*out)]

best, wait = 0, 0
for ep in range(a.epochs):
    model.train()
    for x, y in tr:
        opt.zero_grad(); lossf(model(x.to(dev)), y.to(dev)).backward(); opt.step()
    P, Y = predict(va); auc = roc_auc_score(Y, P, average="macro")
    print(f"epoch {ep+1}: val macro-AUROC {auc:.4f}", flush=True)
    if auc > best:
        best, wait = auc, 0
        torch.save(model.state_dict(), f"weights/{a.model}.tmp")
    else:
        wait += 1
        if wait == 6: break

model.load_state_dict(torch.load(f"weights/{a.model}.tmp"))
P, Y = predict(va)
grid = np.linspace(0.05, 0.95, 91)
th = [max(grid, key=lambda t: f1_score(Y[:, i], P[:, i] > t)) for i in range(5)]
torch.save({"state": model.state_dict(), "mean": mean.tolist(), "std": std.tolist(),
            "thresholds": [float(t) for t in th]}, f"weights/{a.model}.pt")

P, Y = predict(te); H = P > np.array(th)
rng, boot = np.random.default_rng(42), []
for _ in range(1000):  # bootstrap over test records
    i = rng.integers(0, len(Y), len(Y))
    boot.append(roc_auc_score(Y[i], P[i], average="macro"))
res = {"macro_auroc": float(roc_auc_score(Y, P, average="macro")),
       "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
       "macro_f1": float(f1_score(Y, H, average="macro")), "classes": {}}
for i, c in enumerate(CLASSES):
    tn, fp, fn, tp = confusion_matrix(Y[:, i], H[:, i]).ravel()
    res["classes"][c] = {"F1": float(f1_score(Y[:, i], H[:, i])), "sensitivity": float(tp/(tp+fn)),
        "specificity": float(tn/(tn+fp)), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}
json.dump(res, open(f"weights/{a.model}_results.json", "w"), indent=2)
print(json.dumps(res, indent=2))
