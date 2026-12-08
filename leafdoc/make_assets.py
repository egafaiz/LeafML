# -*- coding: utf-8 -*-
"""Membuat aset evaluasi untuk dashboard dari tiga model (S1, S3, S4) dan data uji.
Keluaran di assets/: eval.npz, meta.json, gallery/, gallery.json, lab/, lab.json.
Contoh:  python make_assets.py --work prep/work"""
import argparse, json, os, sys
import cv2, numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
import model as M
import latar

ap = argparse.ArgumentParser()
ap.add_argument('--work', default='prep/work'); ap.add_argument('--res', default='results'); ap.add_argument('--out', default='assets')
ap.add_argument('--swap_n', type=int, default=300)
a = ap.parse_args()
torch.set_num_threads(2)
os.makedirs(os.path.join(a.out, 'gallery'), exist_ok=True); os.makedirs(os.path.join(a.out, 'lab'), exist_ok=True)

df = pd.read_csv(os.path.join(a.work, 'manifest.csv')); imgs = np.load(os.path.join(a.work, 'imgs.npy'), mmap_mode='r')
classes = json.load(open(os.path.join(a.work, 'classes.json'))); NC = len(classes)


def halve(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if any(v.dtype == torch.float32 for v in ck['state_dict'].values() if v.is_floating_point()):
        ck['state_dict'] = {k: (v.half() if v.is_floating_point() else v) for k, v in ck['state_dict'].items()}
        torch.save(ck, path); print('disimpan setengah presisi:', path, os.path.getsize(path) // 1024, 'KB')


models = {}
for s in ('s1', 's3', 's4'):
    p = os.path.join(a.res, f'model_m3_{s}.pt'); halve(p); models[s] = M.load_checkpoint(p)


@torch.no_grad()
def logits_of(m, arr):
    out = []
    for i in range(0, len(arr), 128):
        x = torch.from_numpy(np.ascontiguousarray(arr[i:i + 128])).permute(0, 3, 1, 2).float() / 255.
        out.append(m((x - M.MEAN) / M.STD))
    return torch.cat(out).numpy()


te = df.index[(df.domain == 'PD') & (df.split == 'test')].values
X = np.stack([imgs[i] for i in te]); y = df.cls.values[te]
L, P, F1 = {}, {}, {}
for s, (m, ck) in models.items():
    L[s] = logits_of(m, X); T = float(ck['temperature'])
    e = np.exp(L[s] / T - (L[s] / T).max(1, keepdims=True)); P[s] = e / e.sum(1, keepdims=True)
    F1[s] = float(f1_score(y, P[s].argmax(1), average='macro', labels=range(NC), zero_division=0))
    print(s, 'F1 uji lapangan', round(F1[s], 4), 'acc', round(float((P[s].argmax(1) == y).mean()), 4), 'T', round(T, 3), 't_ok', round(ck['t_ok'], 3), 't_rej', round(ck['t_reject'], 3))
# ---- perbarui metrik di dalam checkpoint dengan nilai dari bobot setengah presisi yang benar-benar dipakai aplikasi
pvt_ = df.index[(df.domain == 'PV') & (df.split == 'test')].values
Xpv = np.stack([imgs[i] for i in pvt_]); ypv = df.cls.values[pvt_]
for s, (m, ck) in models.items():
    conf, wr = P[s].max(1), P[s].argmax(1) != y
    zn = {}
    for k, sel in (('ok', conf >= ck['t_ok']), ('reject', conf < ck['t_reject'])):
        zn[k] = dict(cover=float(sel.mean()), error=float(wr[sel].mean()) if sel.any() else None)
    rv = ~((conf >= ck['t_ok']) | (conf < ck['t_reject'])); zn['review'] = dict(cover=float(rv.mean()), error=float(wr[rv].mean()) if rv.any() else None)
    ck['metrics'] = dict(pd_macro_f1=F1[s], pd_acc=float((P[s].argmax(1) == y).mean()),
                         pv_macro_f1=float(f1_score(ypv, logits_of(m, Xpv).argmax(1), average='macro', labels=range(NC), zero_division=0)), zones={k: zn[k] for k in ('ok', 'review', 'reject')})
    raw = torch.load(os.path.join(a.res, f'model_m3_{s}.pt'), map_location='cpu', weights_only=False); raw['metrics'] = ck['metrics']
    torch.save(raw, os.path.join(a.res, f'model_m3_{s}.pt'))
print('metrik S4 di checkpoint:', json.dumps(models['s4'][1]['metrics'], default=float))
np.savez_compressed(os.path.join(a.out, 'eval.npz'), y=y.astype(np.int16), **{f'p_{s}': P[s].astype(np.float16) for s in P}, logits_s4=L['s4'].astype(np.float32))

# ---- kualitas foto: ambang dari sebaran uji lapangan, lalu hubungan dengan galat
Q = [M.quality(X[i]) for i in range(len(X))]
sharp = np.array([q['sharp'] for q in Q]); bright = np.array([q['bright'] for q in Q]); over = np.array([q['over'] for q in Q]); leaf = np.array([q['leaf'] for q in Q])
th = dict(sharp=float(np.percentile(sharp, 1)), dark=float(max(55.0, np.percentile(bright, 5))), over=float(min(0.25, max(0.10, np.percentile(over, 95)))), leaf=float(np.percentile(leaf, 10)), res=200)
flag = np.array([any(M.quality_flags({**q, 'res': None}, th).values()) for q in Q])
wrong4 = P['s4'].argmax(1) != y
qual = dict(th=th, n_flag=int(flag.sum()), n=int(len(flag)),
            err_flag=float(wrong4[flag].mean()) if flag.any() else None, err_ok=float(wrong4[~flag].mean()))
fl = {k: np.array([M.quality_flags({**q, 'res': None}, th)[k] for q in Q]) for k in ('sharp', 'dark', 'over', 'leaf')}
qual['per_flag'] = {k: dict(n=int(v.sum()), err=float(wrong4[v].mean()) if v.any() else None) for k, v in fl.items()}
print('kualitas:', json.dumps(qual, indent=1))

# ---- per kelas, galeri kesalahan, pasangan tertukar
support = np.bincount(y, minlength=NC)
recall = {s: [float((P[s].argmax(1)[y == c] == c).mean()) if support[c] else None for c in range(NC)] for s in P}
conf4, pred4 = P['s4'].max(1), P['s4'].argmax(1)
ck4 = models['s4'][1]
wrong_idx = np.where(wrong4)[0]; wrong_idx = wrong_idx[np.argsort(-conf4[wrong_idx])][:16]
right_idx = np.where(~wrong4 & (conf4 >= ck4['t_ok']))[0]; right_idx = np.random.RandomState(0).choice(right_idx, 8, replace=False)
gal = []
for kind, idxs in (('salah', wrong_idx), ('benar', right_idx)):
    for r, i in enumerate(idxs):
        fn = f'{kind}_{r:02d}.jpg'
        cv2.imwrite(os.path.join(a.out, 'gallery', fn), cv2.cvtColor(cv2.resize(X[i], (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        gal.append(dict(file=fn, kind=kind, true=classes[int(y[i])], pred=classes[int(pred4[i])], conf=float(conf4[i])))
json.dump(gal, open(os.path.join(a.out, 'gallery.json'), 'w'), ensure_ascii=False, indent=1)
cm = {}
for t, p in zip(y[wrong4], pred4[wrong4]): cm[(int(t), int(p))] = cm.get((int(t), int(p)), 0) + 1
pairs = [dict(true=classes[t], pred=classes[p], n=n) for (t, p), n in sorted(cm.items(), key=lambda kv: -kv[1])[:10]]
tomato_err = float(wrong4[[classes[c].startswith('Tomato') for c in y]].mean())
other_err = float(wrong4[[not classes[c].startswith('Tomato') for c in y]].mean())

# ---- uji tukar latar pada foto laboratorium (uji PlantVillage)
pvt = df.index[(df.domain == 'PV') & (df.split == 'test')].values
rng = np.random.RandomState(0); pvt = rng.permutation(pvt)
swap = {s: [0, 0] for s in models}; orig = {s: [0, 0] for s in models}; used = 0; picks = {}
for i in pvt:
    if used >= a.swap_n: break
    im = np.array(imgs[i]); r = latar.swap_backgrounds(im, seed=3)
    if r is None: continue
    used += 1; yy = int(df.cls.values[i]); batch = [im] + [x for x, _ in r]
    ok_all = True
    pr = {}
    for s, (m, ck) in models.items():
        pb = M.predict_batch(m, ck, batch); pr[s] = pb.argmax(1)
        orig[s][0] += int(pr[s][0] == yy); orig[s][1] += 1
        swap[s][0] += int((pr[s][1:] == yy).sum()); swap[s][1] += 6
    # kandidat contoh: S1 benar pada foto asli, S4 benar pada asli
    if pr['s1'][0] == yy and pr['s4'][0] == yy and classes[yy] not in picks and len(picks) < 6:
        picks[classes[yy]] = (int(i), yy, [int(pr[s][1:].sum() * 0) for s in models])
print('tukar latar (n foto =', used, '):', {s: round(swap[s][0] / swap[s][1], 3) for s in swap}, 'asli:', {s: round(orig[s][0] / orig[s][1], 3) for s in orig})
lab = []
for name, (i, yy, _) in picks.items():
    fn = f'{classes[yy].replace(" ", "_")}.png'
    cv2.imwrite(os.path.join(a.out, 'lab', fn), cv2.cvtColor(np.array(imgs[i]), cv2.COLOR_RGB2BGR))
    lab.append(dict(file=fn, label=classes[yy]))
json.dump(lab, open(os.path.join(a.out, 'lab.json'), 'w'), ensure_ascii=False, indent=1)

meta = dict(f1=F1, recall=recall, support=support.tolist(), quality=qual, pairs=pairs, tomato_err=tomato_err, other_err=other_err,
            swap={s: swap[s][0] / swap[s][1] for s in swap}, swap_orig={s: orig[s][0] / orig[s][1] for s in orig}, swap_n=used,
            ck={s: dict(temperature=float(models[s][1]['temperature']), t_ok=float(models[s][1]['t_ok']), t_reject=float(models[s][1]['t_reject'])) for s in models},
            n_test=int(len(y)))
json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1, ensure_ascii=False)
print('selesai ->', a.out, '| contoh lab:', [x['label'] for x in lab])
