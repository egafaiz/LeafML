# -*- coding: utf-8 -*-
"""Model M3 (ResNet18, layer4 dan kepala dilatih), praproses, dan Grad-CAM untuk aplikasi Streamlit."""
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
SIZE = 112


def build_model(nc=27):
    m = torchvision.models.resnet18()
    m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, nc))
    return m


def load_checkpoint(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = build_model(len(ck['classes']))
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck['state_dict'].items()})   # bobot disimpan setengah presisi
    m.eval()
    return m, ck


def square(img_rgb, size=SIZE):
    """Sama dengan tahap persiapan data: sisi pendek ke `size`, lalu potong persegi di tengah."""
    h, w = img_rgb.shape[:2]
    s = size / min(h, w)
    im = cv2.resize(img_rgb, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    y, x = (h - size) // 2, (w - size) // 2
    return np.ascontiguousarray(im[y:y + size, x:x + size])


def to_input(sq):
    t = torch.from_numpy(np.array(sq)).permute(2, 0, 1).float().unsqueeze(0) / 255.
    return (t - MEAN) / STD


@torch.no_grad()
def predict(model, ck, sq):
    logits = model(to_input(sq))[0]
    probs = torch.softmax(logits / float(ck.get('temperature', 1.0)), 0).numpy()
    return probs


@torch.no_grad()
def predict_batch(model, ck, sqs):
    x = torch.cat([to_input(s) for s in sqs])
    return torch.softmax(model(x) / float(ck.get('temperature', 1.0)), 1).numpy()


def quality(sq, orig_hw=None):
    """Pemeriksaan kualitas foto pada potongan 112 px yang dilihat model. Mengembalikan angka dan penanda."""
    g = cv2.cvtColor(sq, cv2.COLOR_RGB2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    hsv = cv2.cvtColor(sq, cv2.COLOR_RGB2HSV)
    mask = (hsv[..., 0] >= 10) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 40) & (hsv[..., 2] >= 40)
    leaf = float(mask.mean())
    bright = float(g[mask].mean()) if leaf >= 0.10 else float(g.mean())   # cahaya diukur pada piksel daun agar latar hitam atau putih tidak menipu
    over = float((g > 245).mean())
    res = int(min(orig_hw)) if orig_hw else None
    return dict(sharp=sharp, bright=bright, over=over, leaf=leaf, res=res)


QUAL_THRESH = dict(sharp=40.0, dark=70.0, over=0.20, leaf=0.35, res=200)   # diperbarui oleh make_assets.py dari sebaran uji


def quality_flags(q, th=None):
    th = th or QUAL_THRESH
    f = {}
    f['res'] = q['res'] is not None and q['res'] < th['res']
    f['sharp'] = q['sharp'] < th['sharp']
    f['dark'] = q['bright'] < th['dark']
    f['over'] = q['over'] > th['over']
    f['leaf'] = q['leaf'] < th['leaf']
    return f


def zone(conf, ck):
    if conf >= ck['t_ok']:
        return 'ok'
    if conf < ck['t_reject']:
        return 'reject'
    return 'review'


def gradcam(model, sq, cls):
    feats, grads = [], []
    def hook(mod, inp, out):
        feats.append(out)
        out.register_hook(lambda g: grads.append(g))
    h = model.layer4.register_forward_hook(hook)
    try:
        model.zero_grad()
        out = model(to_input(sq))
        out[0, cls].backward()
    finally:
        h.remove()
    w = grads[0].mean((2, 3), keepdim=True)
    cam = torch.relu((w * feats[0]).sum(1))[0].detach().numpy()
    cam = cv2.resize(cam, (sq.shape[1], sq.shape[0]), interpolation=cv2.INTER_CUBIC)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.clip(0.55 * sq + 0.45 * heat, 0, 255).astype(np.uint8)
