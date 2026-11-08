#!/usr/bin/env python3
""" _b5_smoke.py — Task34 冒烟：合成小样本验证并行路径逐位一致性。

流程：
  1. 生成合成 S1（12 帧 512x512 uint8，含已知亚像素漂移 + 噪声），缓存复用；
  2. p23_align  --workers 1 vs 4  -> sp_global.npy / sp_patch.npy 逐字节比对（硬要求：一致）；
  3. p23_refine --workers 1 vs 4  -> aligned.mrc 逐字节比对（硬要求：一致；
     同时覆盖「子进程 FFT workers = fft_workers//workers ≠ 基线 12」的确定性核验）；
  4. 输出 _b5_smoke.json。

用法：python _b5_smoke.py [--workers 4] [--keep]
"""
import os
import sys
import json
import time
import shutil
import hashlib
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _params  # noqa: E402

PY = _params.PY_LOCAL
UID = 'smoke_syn'
S1 = os.path.join(HERE, 'work', 'smoke', f'{UID}.npy')
N_FRAMES, H, W = 12, 512, 512


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def make_syn():
    if os.path.exists(S1):
        return
    os.makedirs(os.path.dirname(S1), exist_ok=True)
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:H, 0:W]
    obj = (np.sin(xx / 23.0) * np.cos(yy / 31.0) * 40
           + rng.normal(0, 8, (H, W)))
    # 已知轨迹（px，含亚像素）：线性漂移 + 正弦抖动
    traj = np.stack([np.linspace(0, 3.7, N_FRAMES) + 0.6 * np.sin(np.arange(N_FRAMES) / 2.0),
                     np.linspace(0, -2.3, N_FRAMES) + 0.5 * np.cos(np.arange(N_FRAMES) / 2.5)],
                    axis=1)
    frames = np.empty((N_FRAMES, H, W), np.uint8)
    for f in range(N_FRAMES):
        dx, dy = traj[f]
        sx = np.clip(np.round(xx - dx).astype(int), 0, W - 1)
        sy = np.clip(np.round(yy - dy).astype(int), 0, H - 1)
        fr = obj[sy, sx] + rng.normal(0, 5, (H, W))
        frames[f] = np.clip(fr, 0, 255).astype(np.uint8)
    np.save(S1, frames)
    print(f"[syn] S1 -> {S1} {frames.shape} {frames.dtype}", flush=True)


def run(cmd, log):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    dt = time.time() - t0
    with open(log, 'w', encoding='utf-8') as f:
        f.write('$ ' + ' '.join(cmd) + '\n\n--- stdout ---\n' + r.stdout
                + '\n--- stderr ---\n' + r.stderr)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:], sep='\n')
        raise RuntimeError(f"rc={r.returncode} (see {log})")
    return dt, r.stdout


def main():
    nw = 4
    if '--workers' in sys.argv:
        nw = int(sys.argv[sys.argv.index('--workers') + 1])
    make_syn()
    wd1 = os.path.join(HERE, 'work', 'smoke', 'w1')
    wdN = os.path.join(HERE, 'work', 'smoke', 'wN')
    for d in (wd1, wdN):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
    res = dict(uid=UID, shape=[N_FRAMES, H, W], workers=nw, steps={})

    A2 = os.path.join(HERE, 'p23_align.py')
    R3 = os.path.join(HERE, 'p23_refine.py')
    base2 = ['--pixel-size', '1.0', '--search-pixel-size', '2.0',
             '--full-group-n', '1', '--patch-group-n', '2',
             '--kv', '300.0', '--cs-mm', '2.7', '--amp', '0.07', '--b-factor', '150.0',
             '--g-rounds', '4', '--p-rounds', '3', '--fft-workers', '12',
             '--score-mode', 'current', '--smooth-weight', '0.5',
             '--patch-grid', '3', '3', '--no-intermediates',
             '--kernel-global', 'template', '--kernel-patch', 'template',
             '--df-init', 'auto', '--beff-nbins', '3200', '--beff-bin-mode', 'k',
             '--beff-nsec', '12', '--beff-n-period', '1.0', '--beff-step-frac', '0.25',
             '--beff-zmin', '2.0', '--beff-guard', 'bad', '--beff-guard-val', '-1000.0',
             '--beff-band-lo', '0.006666666666666667', '--beff-band-hi', '0.25',
             '--outlier-realign', '0', '--patch-size-rule', '0',
             '--kernel-energy', 'off', '--output-bin', '2', '--phase-layer', 'off']

    # ── phase2 w1 / wN ──
    t1, _ = run([PY, '-u', A2, UID, S1, wd1, '--workers', '1'] + base2,
                os.path.join(wd1, 'align_w1.log'))
    t2, _ = run([PY, '-u', A2, UID, S1, wdN, '--workers', str(nw)] + base2,
                os.path.join(wdN, 'align_wN.log'))
    sp_fields = {}
    for name in ('sp_global', 'sp_patch'):
        fa = os.path.join(wd1, f'{UID}_{name}.npy')
        fb = os.path.join(wdN, f'{UID}_{name}.npy')
        sp_fields[name] = dict(w1_md5=md5_file(fa), wN_md5=md5_file(fb),
                               identical=md5_file(fa) == md5_file(fb))
    res['steps']['phase2'] = dict(w1_s=round(t1, 1), wN_s=round(t2, 1), fields=sp_fields)

    # ── phase3 w1 / wN（各自用本臂 phase2 的 sp；N 臂子进程 fft workers = 12//N ≠ 12）──
    b3 = ['--output-bin', '2', '--pixel-size', '1.0', '--multi-proc', '1',
          '--fft-workers', '12', '--stride', '16', '--block', '512',
          '--field-dtype', 'float32', '--check-field', '0', '--no-intermediates']
    t3, _ = run([PY, '-u', R3, UID, S1,
                 os.path.join(wd1, f'{UID}_sp_global.npy'),
                 os.path.join(wd1, f'{UID}_sp_patch.npy'),
                 os.path.join(wd1, f'{UID}_patch_centers_xcf.npy'), wd1,
                 '--workers', '1'] + b3, os.path.join(wd1, 'refine_w1.log'))
    t4, _ = run([PY, '-u', R3, UID, S1,
                 os.path.join(wdN, f'{UID}_sp_global.npy'),
                 os.path.join(wdN, f'{UID}_sp_patch.npy'),
                 os.path.join(wdN, f'{UID}_patch_centers_xcf.npy'), wdN,
                 '--workers', str(nw)] + b3, os.path.join(wdN, 'refine_wN.log'))
    m1 = os.path.join(wd1, f'{UID}_aligned.mrc')
    mN = os.path.join(wdN, f'{UID}_aligned.mrc')
    res['steps']['phase3'] = dict(w1_s=round(t3, 1), wN_s=round(t4, 1),
                                  w1_md5=md5_file(m1), wN_md5=md5_file(mN),
                                  identical=md5_file(m1) == md5_file(mN))

    res['pass'] = (all(v['identical'] for v in sp_fields.values())
                   and res['steps']['phase3']['identical'])
    with open(os.path.join(HERE, '_b5_smoke.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print('SMOKE ' + ('PASS' if res['pass'] else 'FAIL'), flush=True)
    if not res['pass'] and '--keep' not in sys.argv:
        sys.exit(1)


if __name__ == '__main__':
    main()
