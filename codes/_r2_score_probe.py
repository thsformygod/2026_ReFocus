#!/usr/bin/env python3
"""_r2_score_probe.py — 评分核端到端捕获对照。用法：
  python _r2_score_probe.py cpu|gpu   （内部自动 P23_XP_SIM）
执行后打印首个「同输入不同输出」的 current md5 与两侧分值差。"""
import os, sys
mode = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
os.environ['P23_DEBUG_CK'] = '0'
if mode == 'gpu':
    os.environ['P23_XP_SIM'] = '1'
import numpy as np
import hashlib
import p23_align as PA
import p23_xp as _XPM
import p23_score as P23

CAP = {}

def md5a(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()

_orig_score = P23.FastCTFScorer.fast_score
def score_cap(self, x):
    r = _orig_score(self, x)
    CAP[md5a(x)] = r
    return r
P23.FastCTFScorer.fast_score = score_cap

_orig_batch = _XPM.GpuFastCTFScorer.fast_score_batch
def batch_cap(self, X):
    r = _orig_batch(self, X)
    for i in range(X.shape[0]):
        CAP[md5a(X[i])] = float(r[i])
    return r
_XPM.GpuFastCTFScorer.fast_score_batch = batch_cap

if mode == 'gpu':
    _XPM.set_device('gpu') if False else None
    # sim 模式：保持 xp=numpy（Gpu* 类已可用）
import contextlib, io
BASE = ('--pixel-size 1.0 --search-pixel-size 2.0 --full-group-n 1 --patch-group-n 4 '
        '--kv 300.0 --cs-mm 2.7 --amp 0.07 --b-factor 150.0 --g-rounds 2 --p-rounds 2 '
        '--fft-workers 12 --score-mode current --smooth-weight 0.5 --patch-grid 3 3 '
        '--no-intermediates --kernel-global template --kernel-patch template --df-init auto '
        '--beff-nbins 3200 --beff-bin-mode k --beff-nsec 12 --beff-n-period 1.0 '
        '--beff-step-frac 0.25 --beff-zmin 2.0 --beff-guard bad --beff-guard-val -1000.0 '
        '--beff-band-lo 0.006666666666666667 --beff-band-hi 0.25 --outlier-realign 0 '
        '--patch-size-rule 0 --output-bin 2 --phase-layer off').split()
OUT = os.path.join('work', 'smoke', 'scoreprobe_' + mode)
argv = ['p23_align.py', 'smoke10_syn', os.path.join('work', 'smoke', 'smoke10_syn.npy'), OUT,
        '--device', mode, '--workers', '8'] + BASE
old = sys.argv
sys.argv = argv
try:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PA.main()
finally:
    sys.argv = old
print(f'[{mode}] fast_score 捕获 {len(CAP)} 条')
np.save(os.path.join('work', 'smoke', f'scoreprobe_{mode}.npy'),
        np.array(sorted(CAP.items()), dtype=object), allow_pickle=True)
import json
with open(os.path.join('work', 'smoke', f'scoreprobe_{mode}.json'), 'w') as f:
    json.dump(CAP, f)
