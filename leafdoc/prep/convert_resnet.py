# -*- coding: utf-8 -*-
"""Konversi bobot ResNet18 v1 ImageNet (ONNX model zoo, hasil latih Gluon) ke torchvision.models.resnet18."""
import sys, onnx, torch, torchvision
from onnx import numpy_helper
src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
W = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in m.graph.initializer}
model = torchvision.models.resnet18()
sd = model.state_dict()


def stage_key(n):  # nama gluon -> pasangan (conv, bn)
    return n


def put(conv_t, bn_t, base):
    sd[conv_t + '.weight'] = W[base + '_weight'] if (base + '_weight') in W else None


# peta eksplisit
mp = {'conv1': ('resnetv15_conv0', 'resnetv15_batchnorm0')}
for s in range(1, 5):
    for b in range(2):
        for k in range(2):
            # gluon: conv indeks berjalan per stage; blok pertama stage>1 memiliki downsample di conv2
            pass
names = [i.name for i in m.graph.initializer]
convs = [n for n in names if n.endswith('_weight') and 'conv' in n]
bns = sorted({n.rsplit('_', 1)[0] for n in names if n.endswith('_gamma')})
# urutan graf Conv -> pasangan BN
conv_nodes = [n for n in m.graph.node if n.op_type == 'Conv']
bn_nodes = {n.input[0]: n for n in m.graph.node if n.op_type == 'BatchNormalization'}
pairs = []
for c in conv_nodes:
    bn = bn_nodes[c.output[0]]
    pairs.append((c.input[1], bn.input[1], bn.input[2], bn.input[3], bn.input[4]))
# modul torchvision berurutan sesuai topologi graf (downsample mengikuti conv2 blok? cocokkan dengan bentuk)
tv_order = [('conv1', 'bn1')]
for L in range(1, 5):
    for B in range(2):
        tv_order += [(f'layer{L}.{B}.conv1', f'layer{L}.{B}.bn1'), (f'layer{L}.{B}.conv2', f'layer{L}.{B}.bn2')]
        if L > 1 and B == 0:
            tv_order.append((f'layer{L}.{B}.downsample.0', f'layer{L}.{B}.downsample.1'))
# cocokkan berdasarkan nama gluon: stageX_conv0/1 -> conv1/conv2, stageX_conv2 -> downsample
def tvname(w):
    if w == 'resnetv15_conv0_weight': return 'conv1', 'bn1'
    s = w.split('_')  # resnetv15 stageX convY weight
    L = int(s[1][5:]); idx = int(s[2][4:])
    return L, idx
# gluon memberi indeks conv per stage berurutan: blok0: conv0,conv1,(conv2=downsample bila L>1), blok1: conv3.. tergantung versi
by_stage = {}
for p in pairs[1:]:
    L = int(p[0].split('_')[1][5:]); by_stage.setdefault(L, []).append(p)
assign = {('conv1', 'bn1'): pairs[0]}
for L, ps in by_stage.items():
    # urutan di graf: konv blok0 (c1,c2), downsample?, blok1 (c1,c2) -> cocokkan lewat bentuk
    def sh(p): return tuple(W[p[0]].shape)
    seq = ps
    names_tv = [x for x in tv_order if x[0].startswith(f'layer{L}.')]
    # urutkan nama gluon berdasar indeks conv
    seq = sorted(ps, key=lambda p: int(p[0].split('_')[2][4:]))
    # gluon: blok0 conv0,conv1,(conv2 downsample), blok1 conv3,conv4 / atau conv2,conv3 jika tidak ada downsample
    if L > 1:
        order = [seq[0], seq[1], seq[2], seq[3], seq[4]]
        tv = [names_tv[0], names_tv[1], names_tv[4], names_tv[2], names_tv[3]]  # b0c1,b0c2,downsample,b1c1,b1c2
        tv = [names_tv[0], names_tv[1], names_tv[2], names_tv[3], names_tv[4]]
        # tv_order: b0c1,b0c2,ds,b1c1,b1c2 (tambah ds setelah b0c2) -> sama dengan urutan gluon
    else:
        order = seq; tv = names_tv
    for t, p in zip(tv, order):
        assign[t] = p
for (cn, bn), p in assign.items():
    w = W[p[0]]
    assert tuple(sd[cn + '.weight'].shape) == tuple(w.shape), (cn, sd[cn + '.weight'].shape, w.shape)
    sd[cn + '.weight'] = w
    for k, name in zip(['weight', 'bias', 'running_mean', 'running_var'], p[1:]):
        sd[bn + '.' + k] = W[name]
fcw = [n for n in names if 'dense' in n and n.endswith('weight')][0]
fcb = [n for n in names if 'dense' in n and n.endswith('bias')][0]
sd['fc.weight'] = W[fcw]; sd['fc.bias'] = W[fcb]
model.load_state_dict(sd)
torch.save(model.state_dict(), dst)
print('tersimpan', dst, 'pasangan', len(assign))
