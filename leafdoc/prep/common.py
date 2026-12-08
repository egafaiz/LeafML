# -*- coding: utf-8 -*-
import os, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, confusion_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(ROOT, 'work')
RES = os.path.join(ROOT, 'results'); os.makedirs(RES, exist_ok=True)
torch.set_num_threads(2)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NC = 27


def load():
    df = pd.read_csv(os.path.join(WORK, 'manifest.csv'))
    imgs = np.load(os.path.join(WORK, 'imgs.npy'), mmap_mode='r')
    classes = json.load(open(os.path.join(WORK, 'classes.json')))
    return df, imgs, classes


def to_tensor(x):  # uint8 NHWC -> normalised float NCHW
    t = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float() / 255.
    return (t - MEAN) / STD


class SmallCNN(nn.Module):
    """Model 1: empat blok Conv-BN-ReLU-MaxPool + GAP + dropout + FC."""
    def __init__(self, nc=NC, w=(32, 64, 128, 192)):
        super().__init__()
        L, c = [], 3
        for o in w:
            L += [nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2)]
            c = o
        self.f = nn.Sequential(*L); self.drop = nn.Dropout(0.3); self.fc = nn.Linear(c, nc)
    def forward(self, x):
        return self.fc(self.drop(F.adaptive_avg_pool2d(self.f(x), 1).flatten(1)))


def metrics(y, prob, nc=NC):
    p = prob.argmax(1)
    out = dict(acc=accuracy_score(y, p), f1=f1_score(y, p, average='macro', labels=range(nc), zero_division=0))
    try:
        present = [c for c in range(nc) if (y == c).any()]
        oh = np.eye(nc)[y][:, present]
        out['auroc'] = roc_auc_score(oh, prob[:, present], average='macro')
    except Exception:
        out['auroc'] = float('nan')
    conf = prob.max(1); wrong = p != y
    out['hc_err'] = float(((conf > .9) & wrong).sum() / max(1, (conf > .9).sum())) if (conf > .9).any() else 0.0
    out['hc_n'] = int((conf > .9).sum())
    return out


def per_class(y, p, nc=NC):
    cm = confusion_matrix(y, p, labels=range(nc)); rows = []
    N = cm.sum()
    for c in range(nc):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c].sum() - tp; tn = N - tp - fp - fn
        pr = tp / (tp + fp) if tp + fp else 0.; rc = tp / (tp + fn) if tp + fn else 0.
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.
        rows.append(dict(cls=c, TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn), prec=pr * 100, rec=rc * 100, f1=f1 * 100,
                         acc=(tp + tn) / N * 100, spec=tn / (tn + fp) * 100 if tn + fp else 0., support=int(tp + fn)))
    return rows


def risk_coverage(y, prob, grid=(1., .9, .8, .7, .6, .5)):
    conf = prob.max(1); p = prob.argmax(1); o = np.argsort(-conf); out = {}
    for c in grid:
        k = max(1, int(round(c * len(y)))); idx = o[:k]
        out[c] = float((p[idx] != y[idx]).mean())
    return out


def bootstrap_f1(y, p, B=1000, seed=0, nc=NC):
    r = np.random.RandomState(seed); n = len(y); v = []
    for _ in range(B):
        i = r.randint(0, n, n)
        v.append(f1_score(y[i], p[i], average='macro', labels=range(nc), zero_division=0))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def aug_batch(x, g):
    """Augmentasi standar (flip, rotasi, skala, geser, kecerahan/kontras/saturasi) pada batch float [0,1] NCHW."""
    n = x.shape[0]
    ang = (torch.rand(n, generator=g) * 2 - 1) * 25 * np.pi / 180
    sc = 1 / (0.75 + torch.rand(n, generator=g) * 0.4)
    fx = (torch.rand(n, generator=g) < .5).float() * 2 - 1
    fy = (torch.rand(n, generator=g) < .3).float() * 2 - 1
    tx = (torch.rand(n, generator=g) * 2 - 1) * .15; ty = (torch.rand(n, generator=g) * 2 - 1) * .15
    c, s = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([c * fx, -s, tx], 1), torch.stack([s, c * fy, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)
    br = 0.75 + torch.rand(n, 1, 1, 1, generator=g) * .5
    ct = 0.75 + torch.rand(n, 1, 1, 1, generator=g) * .5
    sa = 0.7 + torch.rand(n, 1, 1, 1, generator=g) * .6
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * ct + m
    gray = x.mean(1, keepdim=True); x = (x - gray) * sa + gray
    return (x * br).clamp(0, 1)


def norm(x): return (x - MEAN) / STD


def u8(x):  # uint8 NHWC numpy -> float [0,1] NCHW
    return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float() / 255.


def adapt_subset(df, frac, seed):
    """subsampel stratif dari kolam adaptasi PlantDoc (split == 'adapt'), minimal 1 citra per kelas bila ada"""
    rng = np.random.RandomState(seed); ids = []
    a = df[(df.domain == 'PD') & (df.split == 'adapt')]
    for c, d in a.groupby('cls'):
        k = max(1, int(round(len(d) * frac))); ids += list(rng.choice(d.idx.values, min(k, len(d)), replace=False))
    return np.array(sorted(ids))


def save_pred(tag, **kw):
    os.makedirs(os.path.join(RES, 'preds'), exist_ok=True)
    np.savez_compressed(os.path.join(RES, 'preds', tag + '.npz'), **kw)
