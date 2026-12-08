# -*- coding: utf-8 -*-
"""Melatih model akhir untuk aplikasi: ResNet18 fine-tuning parsial (M3).
Tahap A (skenario S3): PlantVillage latih + augmentasi standar + rekomposisi latar.
Tahap B (skenario S4): adaptasi dengan 100% pool PlantDoc.
Lalu kalibrasi suhu dan ambang zona (OK, tinjau, tolak) dari validasi PlantDoc, evaluasi pada uji, dan simpan checkpoint.

Contoh:  python train_final.py --work prep/work --imagenet resnet18_imagenet.pt --out results
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prep'))
import common
from common import aug_batch, norm, u8, adapt_subset, metrics, risk_coverage
from model import build_model

ap = argparse.ArgumentParser()
ap.add_argument('--work', default='prep/work'); ap.add_argument('--imagenet', default='resnet18_imagenet.pt')
ap.add_argument('--out', default='results'); ap.add_argument('--e1', type=int, default=10); ap.add_argument('--e2', type=int, default=15)
ap.add_argument('--scenario', default='s4', choices=['s1','s3','s4'], help='s1 asli, s3 augmentasi+rekomposisi latar, s4 s3 lalu adaptasi PlantDoc')
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--device', default='auto'); ap.add_argument('--limit', type=int, default=0, help='uji cepat: batasi jumlah batch per epoch')
a = ap.parse_args()
dev = torch.device('cuda' if (a.device == 'auto' and torch.cuda.is_available()) else ('cpu' if a.device == 'auto' else a.device))
torch.manual_seed(a.seed); np.random.seed(a.seed)
common.WORK = a.work
import pandas as pd
df = pd.read_csv(os.path.join(a.work, 'manifest.csv')); imgs = np.load(os.path.join(a.work, 'imgs.npy'), mmap_mode='r')
classes = json.load(open(os.path.join(a.work, 'classes.json'))); NC = len(classes)
os.makedirs(a.out, exist_ok=True)


def make_model():
    m = build_model(NC)
    if os.path.exists(a.imagenet):
        sd = torch.load(a.imagenet, map_location='cpu'); sd = {k: v for k, v in sd.items() if not k.startswith('fc.')}
        print('bobot ImageNet:', m.load_state_dict(sd, strict=False))
    else:
        print('PERINGATAN: bobot ImageNet tidak ditemukan, model dilatih dari acak')
    for p in m.parameters(): p.requires_grad = False
    for t in (m.layer4, m.fc):
        for p in t.parameters(): p.requires_grad = True
    return m.to(dev)


def set_train(m):
    m.train()
    for t in (m.conv1, m.bn1, m.layer1, m.layer2, m.layer3): t.eval()   # bagian beku: BN tetap mode eval


def batches(ids, bs, rng):
    ids = rng.permutation(ids)
    for i in range(0, len(ids) - bs + 1, bs): yield ids[i:i + bs]


def fit(m, ids, epochs, lr, recomp=None, tag='', aug=True):
    opt = torch.optim.AdamW([{'params': m.layer4.parameters(), 'lr': lr * .3}, {'params': m.fc.parameters(), 'lr': lr}], weight_decay=1e-2)
    nb = max(1, len(ids) // a.bs); nb = min(nb, a.limit) if a.limit else nb
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr * .3, lr], total_steps=epochs * nb)
    rng = np.random.RandomState(a.seed); g = torch.Generator().manual_seed(a.seed)
    y_all = df.cls.values
    for ep in range(epochs):
        set_train(m); tl = 0; t0 = time.time()
        for bi, b in enumerate(batches(ids, a.bs, rng)):
            if bi >= nb: break
            x = np.stack([imgs[i] for i in b]).copy()
            if recomp is not None:   # S3: separuh gambar diganti salah satu varian rekomposisi
                for k, i in enumerate(b):
                    j = recomp.get(int(i))
                    if j is not None and rng.rand() < .5: x[k] = recomp_arr[j, rng.randint(recomp_arr.shape[1])]
            xt = (norm(aug_batch(u8(x), g)) if aug else norm(u8(x))).to(dev); y = torch.from_numpy(y_all[b]).long().to(dev)
            loss = F.cross_entropy(m(xt), y, label_smoothing=.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tl += loss.item()
        print(f'{tag} epoch {ep + 1}/{epochs} loss {tl / nb:.4f} ({time.time() - t0:.0f} dtk)', flush=True)


@torch.no_grad()
def logits_of(m, ids):
    m.eval(); out = []
    for i in range(0, len(ids), 128): out.append(m(norm(u8(np.stack([imgs[k] for k in ids[i:i + 128]]))).to(dev)).cpu())
    return torch.cat(out)


def temperature(lg, y):
    t = torch.zeros(1, requires_grad=True); opt = torch.optim.LBFGS([t], lr=.1, max_iter=100)
    def cl():
        opt.zero_grad(); l = F.cross_entropy(lg / t.exp(), y); l.backward(); return l
    opt.step(cl); return float(t.exp())


def zones(conf, wrong, t_ok, t_rej):
    z = np.where(conf >= t_ok, 'ok', np.where(conf < t_rej, 'reject', 'review')); r = {}
    for k in ('ok', 'review', 'reject'):
        s = z == k; r[k] = dict(cover=float(s.mean()), error=float(wrong[s].mean()) if s.any() else None)
    return r


m = make_model()
tr = df.index[(df.domain == 'PV') & (df.split == 'train')].values
recomp = None
rp = os.path.join(a.work, 'recomp.npy')
if os.path.exists(rp):
    recomp_arr = np.load(rp, mmap_mode='r'); ridx = np.load(os.path.join(a.work, 'recomp_idx.npy')); rok = np.load(os.path.join(a.work, 'recomp_ok.npy'))
    recomp = {int(i): n for n, (i, ok) in enumerate(zip(ridx, rok)) if ok}
else:
    print('PERINGATAN: recomp.npy tidak ada (jalankan prep/recompose.py); tahap A tanpa rekomposisi latar')
if a.scenario == 's1':
    recomp = None
fit(m, tr, a.e1, 1e-3, recomp, a.scenario.upper(), aug=(a.scenario != 's1'))
pv_te = df.index[(df.domain == 'PV') & (df.split == 'test')].values
pm = metrics(df.cls.values[pv_te], torch.softmax(logits_of(m, pv_te), 1).numpy()); print('PV uji setelah S3:', pm)
pool = adapt_subset(df, 1.0, a.seed)
if a.scenario == 's4':
    fit(m, pool, a.e2, 4e-4, None, 'S4')

va = df.index[(df.domain == 'PD') & (df.split == 'val')].values; te = df.index[(df.domain == 'PD') & (df.split == 'test')].values
lv, lt = logits_of(m, va), logits_of(m, te); yv, yt = df.cls.values[va], df.cls.values[te]
T = temperature(lv, torch.from_numpy(yv).long())
pv_, pt_ = torch.softmax(lv / T, 1).numpy(), torch.softmax(lt / T, 1).numpy()
# ambang dari validasi: OK = keyakinan terendah dengan galat di zona OK <= 10%; Tolak = keyakinan tertinggi dengan galat <= 80% di zona tolak
cv_, wv = pv_.max(1), pv_.argmax(1) != yv
grid = np.unique(np.round(cv_, 3)); t_ok, t_rej = 0.9, 0.2
for t in grid:
    s = cv_ >= t
    if s.sum() >= 10 and wv[s].mean() <= .10: t_ok = float(t); break
for t in grid[::-1]:
    s = cv_ < t
    if s.sum() >= 10 and wv[s].mean() >= .80: t_rej = float(t); break
t_rej = min(t_rej, t_ok)
mt = metrics(yt, pt_)
rep = dict(pv_test_after_S3=pm, pd_test=mt, temperature=T, t_ok=t_ok, t_reject=t_rej,
           zones_test=zones(pt_.max(1), pt_.argmax(1) != yt, t_ok, t_rej), risk_coverage=risk_coverage(yt, pt_),
           pv_test_final=metrics(df.cls.values[pv_te], torch.softmax(logits_of(m, pv_te), 1).numpy()),
           n=dict(pv_train=len(tr), pool=len(pool), pd_val=len(va), pd_test=len(te)), seed=a.seed, e1=a.e1, e2=a.e2)
json.dump(rep, open(os.path.join(a.out, f'metrics_{a.scenario}.json'), 'w'), indent=1, default=float)
m = m.cpu().eval()
sd16 = {k: (v.half() if v.is_floating_point() else v) for k, v in m.state_dict().items()}   # setengah presisi agar berkas kecil
torch.save(dict(state_dict=sd16, scenario=a.scenario, classes=classes, temperature=T, t_ok=t_ok, t_reject=t_rej, size=112,
                metrics=dict(pd_macro_f1=mt['f1'], pd_acc=mt['acc'], pv_macro_f1=rep['pv_test_final']['f1'], zones=rep['zones_test'])),
           os.path.join(a.out, f'model_m3_{a.scenario}.pt'))
print(json.dumps(rep, indent=1, default=float)[:1800]); print('selesai ->', a.out)
