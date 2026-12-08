# -*- coding: utf-8 -*-
"""Mengunduh PlantVillage (27 kelas, 300 citra acak per kelas, seed 0) dan PlantDoc ke folder data/ di samping prep/."""
import os, glob, random, shutil, subprocess, tempfile
from prep import MAP, PV, PD, DATA


def sh(*cmd, cwd=None):
    subprocess.run(cmd, cwd=cwd, check=True)


def download_plantvillage(cand=300, seed=0):
    if os.path.exists(os.path.join(DATA, 'pv', '.done')):
        print('PlantVillage sudah ada'); return
    tmp = tempfile.mkdtemp(prefix='pv_')
    sh('git', 'clone', '-q', '--depth', '1', '--filter=blob:none', '--no-checkout', 'https://github.com/spMohanty/PlantVillage-Dataset', tmp)
    sh('git', 'sparse-checkout', 'init', '--cone', cwd=tmp)
    sh('git', 'sparse-checkout', 'set', *['raw/color/' + m[1] for m in MAP], cwd=tmp)
    sh('git', 'checkout', '-q', cwd=tmp)
    rng = random.Random(seed)
    for name, pvd, _ in MAP:
        files = sorted(glob.glob(os.path.join(tmp, 'raw', 'color', pvd, '*')))
        rng.shuffle(files)
        dst = os.path.join(PV, pvd); os.makedirs(dst, exist_ok=True)
        for f in files[:cand]: shutil.copy(f, dst)
        print(f'PlantVillage {name:25s} tersedia {len(files):5d}, disimpan {min(cand, len(files))}')
    shutil.rmtree(tmp, ignore_errors=True)
    open(os.path.join(DATA, 'pv', '.done'), 'w').write('ok')


def download_plantdoc():
    if os.path.exists(os.path.join(PD, '.done')):
        print('PlantDoc sudah ada'); return
    tmp = tempfile.mkdtemp(prefix='pd_')
    sh('git', 'clone', '-q', '--depth', '1', 'https://github.com/pratikkayal/PlantDoc-Dataset', tmp)
    for part in ('train', 'test'):
        for name, _, pdd in MAP:
            src = os.path.join(tmp, part, pdd)
            if os.path.isdir(src): shutil.copytree(src, os.path.join(PD, part, pdd), dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    open(os.path.join(PD, '.done'), 'w').write('ok')
    print('PlantDoc tersimpan di', PD)


if __name__ == '__main__':
    os.makedirs(PV, exist_ok=True); os.makedirs(PD, exist_ok=True)
    download_plantvillage(); download_plantdoc()
