#!/usr/bin/env python3
""" _prof2.py — [Task36 棒 2] phase2 GPU 路径分阶段热点 profile（本机可跑）。

方法：
  · 生成中型合成 S1（40 帧 1024x1024 uint16，nF 与 groel 型一致）；
  · P23_XP_SIM=1（numpy 模拟 gpu 分支）同进程跑 p23_align.main()，
    monkeypatch 计时：PA 三段（whiten/pair_cc/peak）、扫描件（shift_batch /
    fast_score_batch 调用次数与累计耗时）、各阶段（bin2+XCF / T1 / T2+rounds /
    correct_global / patch / fusion）；
  · 本机 = numpy/scipy host 执行：段耗时反映 host 侧成本与调用结构；GPU 侧
    单算子成本不同（bincount 原子争用、FFT 吞吐），GPU 结论由集群分阶段日志
    对照（p23_align 已有 per-round/stage 打印），本脚本输出相对热点排序。

用法：python _prof2.py [--frames N] [--size N] [--keep]
"""
import os
import sys
import time
import argparse
import subprocess
import contextlib
import io

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

os.environ['P23_XP_SIM'] = '1'          # 必须在 import p23_align 前设置
os.environ['PYTHONPATH'] = HERE + os.pathsep + os.environ.get('PYTHONPATH', '')

import p23_phase
import p23_align as PA
import p23_xp as _XPM

T = {}
CNT = {}


def timed(cls_name, meth):
    fn = getattr(cls_name, meth)
    key = f'{cls_name.__name__}.{meth}'

    def wrap(*a, **kw):
        t0 = time.perf_counter()
        r = fn(*a, **kw)
        dt = time.perf_counter() - t0
        t, c = T.get(key, (0.0, 0))
        T[key] = (t + dt, c + 1)
        return r
    setattr(cls_name, meth, wrap)
    CNT[key] = 0


def make_syn(nF, S, path):
    """nF 帧 S x S uint16：高斯点 + 平滑漂移 + 噪声（确定性）。"""
    rng = np.random.default_rng(36)
    yy, xx = np.mgrid[0:S, 0:S]
    obj = (np.exp(-((xx - S * 0.4) ** 2 + (yy - S * 0.6) ** 2) / (2 * (S / 12) ** 2)) * 180
           + rng.normal(0, 6, (S, S)))
    traj = np.stack([np.linspace(0, 3.1, nF) + 0.5 * np.sin(np.arange(nF) / 2.0),
                     np.linspace(0, -2.0, nF) + 0.4 * np.cos(np.arange(nF) / 2.5)], axis=1)
    frames = np.empty((nF, S, S), np.uint16)
    for f in range(nF):
        dx, dy = traj[f]
        sx = np.clip(np.round(xx - dx).astype(int), 0, S - 1)
        sy = np.clip(np.round(yy - dy).astype(int), 0, S - 1)
        frames[f] = np.clip(obj[sy, sx] + rng.normal(0, 5, (S, S)), 0, 65535).astype(np.uint16)
    np.save(path, frames)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=40)
    ap.add_argument('--size', type=int, default=1024)
    ap.add_argument('--keep', action='store_true')
    args = ap.parse_args()

    wd = os.path.join(HERE, 'work', 'prof2')
    os.makedirs(wd, exist_ok=True)
    s1 = make_syn(args.frames, args.size, os.path.join(wd, 'prof_syn.npy'))
    out = os.path.join(wd, 'out')
    os.makedirs(out, exist_ok=True)

    # monkeypatch 计时件
    for cls, m in ((p23_phase.PhaseAligner, 'whiten_w'),
                   (p23_phase.PhaseAligner, 'pair_cc'),
                   (p23_phase.PhaseAligner, 'two_stage_peak'),
                   (p23_phase.PhaseAligner, 'pair_estimate'),
                   (_XPM.GpuPhaseShifter, 'shift'),
                   (_XPM.GpuPhaseShifter, 'shift_batch'),
                   (_XPM.GpuFastCTFScorer, 'fast_score_batch'),
                   (_XPM.GpuFastCTFScorer, 'fast_score')):
        timed(cls, m)

    argv = ['p23_align.py', 'prof_syn', s1, out,
            '--device', 'gpu', '--workers', '8',
            '--pixel-size', '0.868', '--search-pixel-size', '2.0',
            '--full-group-n', '1', '--patch-group-n', '4',
            '--kv', '300.0', '--cs-mm', '2.7', '--amp', '0.07', '--b-factor', '150.0',
            '--g-rounds', '8', '--p-rounds', '6', '--fft-workers', '2',
            '--score-mode', 'current', '--smooth-weight', '0.5',
            '--patch-grid', '5', '5', '--no-intermediates',
            '--kernel-global', 'template', '--kernel-patch', 'template',
            '--df-init', 'auto', '--beff-nbins', '3200', '--beff-bin-mode', 'k',
            '--beff-nsec', '12', '--beff-n-period', '1.0', '--beff-step-frac', '0.25',
            '--beff-zmin', '2.0', '--beff-guard', 'bad', '--beff-guard-val', '-1000.0',
            '--beff-band-lo', '0.006666666666666667', '--beff-band-hi', '0.25',
            '--outlier-realign', '0', '--patch-size-rule', '0',
            '--kernel-energy', 'off', '--output-bin', '1']

    old_argv = sys.argv
    sys.argv = argv
    t_all = time.perf_counter()
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            PA.main()
        log = buf.getvalue()
    finally:
        sys.argv = old_argv
    total = time.perf_counter() - t_all

    # 解析阶段日志
    import re
    stages = {}
    for key, pat in (('bin2+XCF', r' bin2 \+ XCF build: ([\d.]+)s'),
                     ('PA', r'\[stage\] phase-align layer = ([\d.]+)s'),
                     ('patch', r'\[stage\] patch search = ([\d.]+)s'),
                     ('fusion', r'Fusion: .+ \((\d+)s\)')):
        m = re.search(pat, log)
        stages[key] = float(m.group(1)) if m else None
    rounds = re.findall(r' R(\d+): score=\S+ frozen=\S+ Ed2=\S+ maxD=\S+ \(([\d.]+)s\)', log)
    t1 = re.search(r'\[tc·T1·gpu\] sequential pass done ([\d.]+)s', log)

    print('\n===== _prof2 阶段热点（P23_XP_SIM host 计时）=====')
    print(f'样本: {args.frames} 帧 {args.size}x{args.size} uint16 | 总 {total:.1f}s')
    for k, v in stages.items():
        print(f'  {k:14s}: {v if v is not None else "n/a"}s')
    if t1:
        print(f'  T1 seq pass   : {t1.group(1)}s')
    if rounds:
        rs = [float(r[1]) for r in rounds]
        print(f'  T2 rounds     : {sum(rs):.1f}s（{len(rs)} 轮，均 {sum(rs)/len(rs):.2f}s）')

    print('\n-- 计时件（host 累计 / 次数 / 均）--')
    rows = sorted(T.items(), key=lambda kv: -kv[1][0])
    for k, (t, c) in rows:
        print(f'  {k:38s}: {t:7.2f}s  x{c:<5d} {t/c*1000:8.2f} ms/次')
    scan_n = CNT.get("GpuFastCTFScorer.fast_score_batch", 0)
    sb_n = CNT.get("GpuPhaseShifter.shift_batch", 0)
    if scan_n:
        print(f'\n  扫描总数(fast_score_batch)={scan_n}  shift_batch={sb_n}  '
              f'扫描/帧={scan_n/max(1, args.frames):.1f}')

    print('\n-- 热点排序（host 段）--')
    hot = sorted(((k, t) for k, (t, c) in T.items()), key=lambda kv: -kv[1])[:6]
    for k, t in hot:
        print(f'  {k}: {t:.2f}s ({t/total*100:.0f}%)')

    if not args.keep:
        import shutil
        shutil.rmtree(wd, ignore_errors=True)


if __name__ == '__main__':
    main()
