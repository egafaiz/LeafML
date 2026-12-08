# -*- coding: utf-8 -*-
"""Skenario 3: rekomposisi latar belakang. Daun PlantVillage disegmentasi secara klasik (jarak warna dari
latar seragam + morfologi + komponen terbesar), lalu ditempel pada latar prosedural (tanah, rumput,
mulsa, dedaunan, kayu) dengan variasi blur, pencahayaan, dan bayangan lembut. Pengganti SAM/DTD, yang tidak terjangkau."""
import os, numpy as np, pandas as pd, cv2, json

ROOT = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.join(ROOT, 'work')
S = 112


def segment(im):
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = np.concatenate([lab[:4].reshape(-1, 3), lab[-4:].reshape(-1, 3), lab[:, :4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3)])
    ref = np.median(b, 0)
    d = np.linalg.norm(lab - ref, axis=2)
    d8 = np.clip(d * 4, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1: return None
    j = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); m = (lbl == j).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    full = np.zeros_like(m); cv2.drawContours(full, cnts, -1, 255, -1)
    frac = full.mean() / 255
    if frac < .08 or frac > .97: return None
    return full


def noise(rng, scale, oct=4):
    out = np.zeros((S, S), np.float32); amp = 1.
    for o in range(oct):
        g = rng.rand(max(2, S // (scale // (2 ** o) or 1)) + 1, max(2, S // (scale // (2 ** o) or 1)) + 1).astype(np.float32)
        out += amp * cv2.resize(g, (S, S), interpolation=cv2.INTER_CUBIC); amp *= .5
    out -= out.min(); return out / (out.max() + 1e-6)


def background(rng):
    kind = rng.randint(6)
    n1, n2 = noise(rng, 32), noise(rng, 8)
    if kind == 0:   # tanah
        base = np.array([rng.randint(70, 120), rng.randint(45, 80), rng.randint(25, 55)], np.float32)
        bg = base[None, None] * (.55 + .9 * n1[..., None]) + (n2[..., None] - .5) * 40
    elif kind == 1:  # rumput
        base = np.array([rng.randint(40, 90), rng.randint(90, 150), rng.randint(25, 60)], np.float32)
        bg = base[None, None] * (.6 + .8 * n2[..., None]) * (.8 + .4 * n1[..., None])
    elif kind == 2:  # mulsa / jerami
        base = np.array([rng.randint(140, 200), rng.randint(110, 160), rng.randint(60, 110)], np.float32)
        st = cv2.GaussianBlur(rng.rand(S, S).astype(np.float32), (1, 15), 0); st = (st - st.min()) / (st.max() - st.min() + 1e-6)
        bg = base[None, None] * (.6 + .7 * st[..., None]) * (.85 + .3 * n1[..., None])
    elif kind == 3:  # dedaunan gelap berlapis
        bg = np.zeros((S, S, 3), np.float32) + np.array([25, 55, 20], np.float32)
        for _ in range(26):
            c = (rng.randint(S), rng.randint(S)); ax = (rng.randint(8, 24), rng.randint(4, 11))
            col = (int(rng.randint(20, 80)), int(rng.randint(70, 150)), int(rng.randint(20, 70)))
            cv2.ellipse(bg, c, ax, rng.randint(180), 0, 360, col, -1)
        bg *= (.7 + .5 * n1[..., None])
    elif kind == 4:  # kayu / pot
        base = np.array([rng.randint(90, 150), rng.randint(60, 100), rng.randint(35, 70)], np.float32)
        st = cv2.GaussianBlur(rng.rand(S, S).astype(np.float32), (21, 1), 0); st = (st - st.min()) / (st.max() - st.min() + 1e-6)
        bg = base[None, None] * (.6 + .8 * st[..., None])
    else:            # langit/kabur terang dengan gradien
        g = np.linspace(0, 1, S, dtype=np.float32)[:, None]
        bg = np.stack([140 + 60 * g.repeat(S, 1), 170 + 50 * g.repeat(S, 1), 200 - 40 * g.repeat(S, 1)], -1) * (.8 + .4 * n1[..., None])
    bg = np.clip(bg, 0, 255)
    if rng.rand() < .5:
        bg = cv2.GaussianBlur(bg, (0, 0), rng.uniform(.8, 2.5))
    return bg


def compose(im, rng):
    m = segment(im)
    if m is None: return None
    bg = background(rng)
    # transformasi acak daun (skala, rotasi, geser) agar posisi tidak selalu di tengah
    sc = rng.uniform(.8, 1.1); ang = rng.uniform(-35, 35)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, sc); M[:, 2] += rng.uniform(-9, 9, 2)
    im2 = cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m2 = cv2.warpAffine(m, M, (S, S), flags=cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(m2.astype(np.float32) / 255, (0, 0), 1.0)[..., None]
    # bayangan lembut
    sh = cv2.GaussianBlur(np.roll(m2.astype(np.float32) / 255, (4, 4), (0, 1)), (0, 0), 3)[..., None] * .35
    bg = bg * (1 - sh)
    out = im2.astype(np.float32) * a + bg * (1 - a)
    out *= rng.uniform(.8, 1.15)
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    df = pd.read_csv(os.path.join(WORK, 'manifest.csv')); imgs = np.load(os.path.join(WORK, 'imgs.npy'), mmap_mode='r')
    rng = np.random.RandomState(7)
    idx = df.index[(df.domain == 'PV') & (df.split == 'train')].values
    K = 2; out = np.zeros((len(idx), K, S, S, 3), np.uint8); ok = np.zeros(len(idx), bool)
    fail = 0
    for n, i in enumerate(idx):
        im = np.array(imgs[i]); m = segment(im)
        if m is None: fail += 1; out[n] = im[None]; continue
        ok[n] = True
        for k in range(K): out[n, k] = compose(im, rng)
    np.save(os.path.join(WORK, 'recomp.npy'), out); np.save(os.path.join(WORK, 'recomp_idx.npy'), idx); np.save(os.path.join(WORK, 'recomp_ok.npy'), ok)
    print('segmentasi gagal:', fail, 'dari', len(idx))
    # contoh untuk gambar laporan
    sel = idx[::len(idx) // 6][:6]
    print(sel)
