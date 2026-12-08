# -*- coding: utf-8 -*-
"""Tahap 1: audit data, pemetaan kelas, klaster pHash, partisi terkunci, dan cache citra 112x112."""
import os, sys, glob, json, random, collections
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(ROOT), 'data')
OUT = os.path.join(ROOT, 'work'); os.makedirs(OUT, exist_ok=True)
PV = os.path.join(DATA, 'pv', 'raw', 'color')
PD = os.path.join(DATA, 'plantdoc')
SIZE = 112
# nama kelas bersama -> (folder PlantVillage, folder PlantDoc)
MAP = [
 ('Apple scab', 'Apple___Apple_scab', 'Apple Scab Leaf'),
 ('Apple healthy', 'Apple___healthy', 'Apple leaf'),
 ('Apple cedar rust', 'Apple___Cedar_apple_rust', 'Apple rust leaf'),
 ('Pepper healthy', 'Pepper,_bell___healthy', 'Bell_pepper leaf'),
 ('Pepper bacterial spot', 'Pepper,_bell___Bacterial_spot', 'Bell_pepper leaf spot'),
 ('Blueberry healthy', 'Blueberry___healthy', 'Blueberry leaf'),
 ('Cherry healthy', 'Cherry_(including_sour)___healthy', 'Cherry leaf'),
 ('Corn gray leaf spot', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn Gray leaf spot'),
 ('Corn blight', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn leaf blight'),
 ('Corn rust', 'Corn_(maize)___Common_rust_', 'Corn rust leaf'),
 ('Peach healthy', 'Peach___healthy', 'Peach leaf'),
 ('Potato early blight', 'Potato___Early_blight', 'Potato leaf early blight'),
 ('Potato late blight', 'Potato___Late_blight', 'Potato leaf late blight'),
 ('Raspberry healthy', 'Raspberry___healthy', 'Raspberry leaf'),
 ('Soybean healthy', 'Soybean___healthy', 'Soyabean leaf'),
 ('Squash powdery mildew', 'Squash___Powdery_mildew', 'Squash Powdery mildew leaf'),
 ('Strawberry healthy', 'Strawberry___healthy', 'Strawberry leaf'),
 ('Tomato early blight', 'Tomato___Early_blight', 'Tomato Early blight leaf'),
 ('Tomato septoria', 'Tomato___Septoria_leaf_spot', 'Tomato Septoria leaf spot'),
 ('Tomato healthy', 'Tomato___healthy', 'Tomato leaf'),
 ('Tomato bacterial spot', 'Tomato___Bacterial_spot', 'Tomato leaf bacterial spot'),
 ('Tomato late blight', 'Tomato___Late_blight', 'Tomato leaf late blight'),
 ('Tomato mosaic virus', 'Tomato___Tomato_mosaic_virus', 'Tomato leaf mosaic virus'),
 ('Tomato yellow curl virus', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato leaf yellow virus'),
 ('Tomato leaf mold', 'Tomato___Leaf_Mold', 'Tomato mold leaf'),
 ('Grape healthy', 'Grape___healthy', 'grape leaf'),
 ('Grape black rot', 'Grape___Black_rot', 'grape leaf black rot'),
]
CLASSES = [m[0] for m in MAP]
CAND = 300  # kandidat per kelas PlantVillage (acak, seed 0) sebelum pengelompokan
CAPS = {'train': 110, 'val': 30, 'test': 40}


def read_square(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        from PIL import Image
        im = np.array(Image.open(path).convert('RGB'))[:, :, ::-1]
    h, w = im.shape[:2]
    s = SIZE / min(h, w)
    im = cv2.resize(im, (max(SIZE, round(w * s)), max(SIZE, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    y, x = (h - SIZE) // 2, (w - SIZE) // 2
    return cv2.cvtColor(im[y:y + SIZE, x:x + SIZE], cv2.COLOR_BGR2RGB)


def phash(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        from PIL import Image
        im = np.array(Image.open(path).convert('L'))
    g = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8]
    med = np.median(d[1:].ravel())
    bits = (d > med).ravel()
    return int(''.join('1' if b else '0' for b in bits), 2)


def work(p):
    return phash(p), read_square(p)


def cluster(hashes, thr):
    n = len(hashes); par = list(range(n))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if bin(hashes[i] ^ hashes[j]).count('1') <= thr:
                a, b = f(i), f(j)
                if a != b: par[a] = b
    return [f(i) for i in range(n)]


def split_groups(groups, ratios, rng):
    """tetapkan grup utuh ke partisi sehingga proporsi mendekati rasio; mengembalikan dict grup->partisi"""
    ids = sorted(set(groups)); rng.shuffle(ids)
    cnt = collections.Counter(groups)
    names = list(ratios); total = sum(cnt.values()); filled = {k: 0 for k in names}
    out = {}
    for g in sorted(ids, key=lambda g: -cnt[g]):
        # partisi yang paling kurang terisi relatif terhadap targetnya
        k = min(names, key=lambda k: filled[k] / (ratios[k] * total))
        out[g] = k; filled[k] += cnt[g]
    return out


def main():
    rng = random.Random(0)
    rows = []
    # ---- PlantVillage
    with Pool(2) as pool:
        for ci, (name, pvd, pdd) in enumerate(MAP):
            files = sorted(glob.glob(os.path.join(PV, pvd, '*')))
            n_all = len(files)
            rng.shuffle(files); files = files[:CAND]
            res = pool.map(work, files, chunksize=8)
            hs = [r[0] for r in res]
            g = cluster(hs, 6)
            sp = split_groups(g, {'train': .70, 'val': .15, 'test': .15}, rng)
            idx = collections.defaultdict(list)
            for i, gi in enumerate(g): idx[sp[gi]].append(i)
            for part, lst in idx.items():
                rng.shuffle(lst)
                keep = lst[:CAPS[part]]
                for i in keep:
                    rows.append(dict(domain='PV', cls=ci, name=name, split=part, group=f'pv{ci}_{g[i]}', path=os.path.relpath(files[i], DATA), n_all=n_all, _img=res[i][1]))
            print('PV', name, n_all, {k: len(v) for k, v in idx.items()}, flush=True)
    # ---- PlantDoc (train+test folder digabung, lalu partisi sendiri 60/10/30)
    with Pool(2) as pool:
        for ci, (name, pvd, pdd) in enumerate(MAP):
            files = sorted(glob.glob(os.path.join(PD, 'train', pdd, '*')) + glob.glob(os.path.join(PD, 'test', pdd, '*')))
            res = pool.map(work, files, chunksize=8)
            g = cluster([r[0] for r in res], 6)
            sp = split_groups(g, {'adapt': .60, 'val': .10, 'test': .30}, rng)
            for i, gi in enumerate(g):
                rows.append(dict(domain='PD', cls=ci, name=name, split=sp[gi], group=f'pd{ci}_{gi}', path=os.path.relpath(files[i], DATA), n_all=len(files), _img=res[i][1]))
            print('PD', name, len(files), flush=True)
    df = pd.DataFrame(rows)
    imgs = np.stack(df.pop('_img').values).astype(np.uint8)
    df['idx'] = np.arange(len(df))
    np.save(os.path.join(OUT, 'imgs.npy'), imgs)
    df.to_csv(os.path.join(OUT, 'manifest.csv'), index=False)
    json.dump(CLASSES, open(os.path.join(OUT, 'classes.json'), 'w'))
    print(df.groupby(['domain', 'split']).size())
    print(imgs.shape)


if __name__ == '__main__':
    main()
