#!/usr/bin/env python3
""" _prof.py — Task34 棒 0：p23 分相 profile（groel_77-7_007）。

两种模式（默认 micro，秒级、可在代理进程树内直跑）：

  micro  微基准：用真实尺寸数组（groel：S1 40x4092x5760、XCF 1776x1251、
         输出谱 1776x1251cmp）逐算子计时 —— phase2 的 shift/fast_score/一次候选评估、
         phase3 的 gather(PatchField.correct)/FFT/Ramp/fourier_crop。
         宏观分相计时取自 Task32 b3 基线日志（groel：phase2 150.0s、phase3 88.1s，
         内部 stage 行），本模式补齐算子级热点。
  full   完整 cProfile：子进程 cProfile 跑 phase2（p23_align）与 phase3（p23_refine，
         复用 Task32 b3 的 sp_global/sp_patch/patch_centers/xcf_info），解析 pstats
         按桶聚合（fft/shift/score/gather/pa/fusion/io/other），写 profile_full.json。
         （重负载，供监督者后台执行；phase3 输出另与基线 mrc 做 md5 自洽核对。）

产出：
  profile_micro.json   micro 模式原始计时
  profile_full.json    full 模式桶聚合（仅 full）
  （profile.md 由棒 0 报告统一撰写，本脚本只落数据）

用法：
  python _prof.py micro
  python _prof.py full [--uid groel_77-7_007]
"""
import os
import sys
import json
import time
import argparse
import hashlib
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _params  # noqa: E402

PY = _params.PY_LOCAL
UID = 'groel_77-7_007'
DS = 'EMPIAR_11170'
S1 = os.path.join(HERE, 'work', 's1', f'{DS}_{UID}.npy')
# Task32 b3 基线（只读）：phase2 产物 + 输出 mrc（full 模式复用其 sp 三件套做 phase3）
B32 = os.path.normpath(os.path.join(HERE, '..', '..', 'Task32_p23_integrate', 'codes'))
B3_WD = os.path.join(B32, 'work', 'b3', f'{DS}_{UID}')


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ═══════════════════════════════════════════════════════════════
# micro 模式
# ═══════════════════════════════════════════════════════════════
def bench(fn, n, *a, **kw):
    """n 次计时取 median/min（秒）。"""
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(*a, **kw)
        ts.append(time.perf_counter() - t0)
    return dict(median_s=round(float(np.median(ts)), 4),
                min_s=round(float(np.min(ts)), 4), n=n)


def run_micro(n_rep=5):
    import p23_align as PA
    import p23_refine as PR
    from p23_score import FastCTFScorer, parabola_scan_opt

    out = dict(uid=UID, s1=S1, fft_workers=_params.COMMON['fft_workers'])
    frames = np.load(S1, mmap_mode='r')
    nF, H, W = frames.shape
    out['frames'] = [nF, H, W]

    # ── 尺寸（与 phase2/phase3 真实路径一致）──
    sps = _params.COMMON['search_pixel_size']
    raw_px = _params.get(UID)['raw_px']
    target_xb = sps / raw_px
    cxH = int(H / target_xb + 0.5) // 2 * 2
    xW = int(W / target_xb + 0.5)
    cxX = xW // 2 + 1
    out['xcf'] = [cxH, cxX]

    fw = _params.COMMON['fft_workers']

    # ── phase2 算子 ──
    xf = (np.random.default_rng(0).standard_normal((2, cxH, cxX))
          + 1j * np.random.default_rng(1).standard_normal((2, cxH, cxX))).astype(np.complex64)
    shifter = PA.PhaseShifterFast(cxX, cxH)
    sp = np.zeros((2, 2), np.float64)
    al = np.zeros((cxH, cxX), np.complex64)
    for i in range(2):
        al += shifter.shift(xf[i], 0, 0)
    fs = FastCTFScorer(12000.0, cxH, cxX, pixel_a=raw_px * 2.304, kv=300.0, cs_mm=2.7,
                       amp_w=0.07, bfactor=150.0)

    out['p2_shift_1call'] = bench(shifter.shift, n_rep, xf[0], -1.0, -1.0)
    out['p2_fast_score_1call'] = bench(fs.fast_score, n_rep, al)
    # 一次完整候选评估（shift+subtract+score，parabola_scan_opt 循环体）
    def _cand():
        shifted = shifter.shift(xf[0], -0.5, -1.0)
        cur = al - al + shifted
        return fs.fast_score(cur)
    out['p2_candidate_1call'] = bench(_cand, n_rep)
    out['p2_peaks_n'] = len(fs._peaks)

    # 4 候选扫描整体（含抛物线拟合）
    da = [-1.0, -1.0 / 3, 1.0 / 3, 1.0]
    out['p2_parabola_scan_1call'] = bench(
        parabola_scan_opt, n_rep, da, al, xf, sp, 0, 0, fs, shifter, raw_px * 2.304)

    # ── phase2 bin2+XCF 单帧 ──
    _fr = np.asarray(frames[0], dtype=np.float32)
    fbi = (_fr[::2, ::2] + _fr[1::2, ::2] + _fr[::2, 1::2] + _fr[1::2, 1::2]) * np.float32(0.25)
    out['p2_bin2xfft_1frame'] = bench(lambda: PR.fft_rfft2(fbi, workers=fw), n_rep)

    # ── phase3 算子（真实位移场路径）──
    out_bin = _params.get(UID)['output_bin']            # groel = 1
    outW = W // out_bin; outH = H // out_bin
    out_cmpX = outW // 2 + 1; out_cmpY = outH
    in_cmpX = W // 2 + 1; in_cmpY = H
    sp_p_raw = (np.random.default_rng(2).standard_normal((nF, 25, 2)) * 0.1).astype(np.float32)
    centers_xcf = np.load(os.path.join(B3_WD, f'{UID}_patch_centers_xcf.npy'))
    centers_raw = centers_xcf * (raw_px * 2.304)
    pf = PR.PatchField(W, H, centers_raw, np.zeros(25, bool), stride=16, fdtype=np.float32)
    ramp = PR.RampCropped(in_cmpY, in_cmpX, out_cmpX, out_cmpY)

    frame0 = np.asarray(frames[0])
    sh = sp_p_raw[0]
    out['p3_gather_correct_1frame'] = bench(pf.correct, n_rep, frame0, sh,
                                            block=512, interp='bilinear')
    corrected = pf.correct(frame0, sh, block=512, interp='bilinear')
    out['p3_fft_rfft2_1frame'] = bench(PR.fft_rfft2, n_rep, corrected, workers=fw)
    cfft = PR.fft_rfft2(corrected, workers=fw).astype(np.complex64)
    out['p3_fourier_crop_1frame'] = bench(PR.fourier_crop, n_rep, cfft, in_cmpX, in_cmpY,
                                          out_cmpX, out_cmpY)
    cropped = PR.fourier_crop(cfft, in_cmpX, in_cmpY, out_cmpX, out_cmpY)
    out['p3_ramp_apply_1frame'] = bench(ramp.apply, n_rep, cropped, -0.5, -0.5)
    # phase3 单帧全链（gather+fft+crop+ramp，不含 IO）
    def _p3frame():
        c = pf.correct(frame0, sh, block=512, interp='bilinear')
        c = PR.fft_rfft2(c, workers=fw).astype(np.complex64)
        c = PR.fourier_crop(c, in_cmpX, in_cmpY, out_cmpX, out_cmpY)
        return ramp.apply(c, -0.5, -0.5)
    out['p3_frame_chain_1frame'] = bench(_p3frame, max(3, n_rep // 2))
    out['p3_out_spec_MB'] = round(cropped.nbytes / 1e6, 1)
    out['p3_frame_io_read_1frame'] = bench(lambda: np.asarray(frames[0]), n_rep)

    with open(os.path.join(HERE, 'profile_micro.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# ═══════════════════════════════════════════════════════════════
# full 模式（cProfile 子进程，重负载 —— 供监督者后台执行）
# ═══════════════════════════════════════════════════════════════
P2_BUCKETS = [
    ('fft', ('fft_rfft2', 'fft_irfft2', 'scipy')),
    ('shift', ('shift',)),
    ('score', ('fast_score',)),
    ('pa', ('p23_phase',)),
    ('fusion', ('fuse_and_average',)),
    ('search_fit', ('parabola_scan', 'lstsq', 'vstack')),
    ('io', ('save', 'write_mrc', 'load', 'imwrite')),
]
P3_BUCKETS = [
    ('fft', ('fft_rfft2', 'fft_irfft2', 'scipy')),
    ('gather', ('correct',)),
    ('ramp', ('apply',)),
    ('crop', ('fourier_crop',)),
    ('io', ('save', 'write_mrc', 'load')),
]


def _agg(pstats_path, buckets):
    import pstats
    st = pstats.Stats(pstats_path)
    rows = {}
    for (fn, ln, name), (cc, nc, tt, ct, callers) in st.stats.items():
        key = f'{os.path.basename(fn)}:{name}'
        rows.setdefault(key, [0.0, 0.0, nc])
        rows[key][0] += tt
        rows[key][1] += ct
        rows[key][2] = nc
    agg = {b: 0.0 for b, _ in buckets}
    agg['other'] = 0.0
    for key, (tt, ct, nc) in rows.items():
        hit = None
        for b, pats in buckets:
            if any(p.lower() in key.lower() for p in pats):
                hit = b
                break
        agg[hit or 'other'] += tt
    total = sum(agg.values())
    agg = {k: round(v, 2) for k, v in agg.items()}
    top = sorted(rows.items(), key=lambda kv: -kv[1][0])[:25]
    return dict(buckets_tottime_s=agg, total_tottime_s=round(total, 2),
                wall_hint_s=round(st.total_tt, 1),
                top25=[dict(func=k, tottime_s=round(v[0], 3), cumtime_s=round(v[1], 3),
                            ncalls=v[2]) for k, v in top])


def run_full(uid=UID):
    ds = _params.get(uid)['dataset']
    s1 = os.path.join(HERE, 'work', 's1', f'{ds}_{uid}.npy')
    b3wd = os.path.join(B32, 'work', 'b3', f'{ds}_{uid}')
    wd = os.path.join(HERE, 'work', 'prof', f'{ds}_{uid}')
    os.makedirs(wd, exist_ok=True)
    g = _params.get(uid)
    C = _params.COMMON
    res = dict(uid=uid)

    # ── phase2（cProfile 子进程）──
    cmd2 = [PY, '-m', 'cProfile', '-o', os.path.join(wd, 'prof2.out'),
            os.path.join(HERE, 'p23_align.py'), uid, s1, wd,
            '--pixel-size', str(g['raw_px']), '--search-pixel-size', str(C['search_pixel_size']),
            '--full-group-n', '1', '--patch-group-n', '4',
            '--kv', str(g['kv']), '--cs-mm', str(g['cs']), '--amp', '0.07',
            '--b-factor', '150.0', '--g-rounds', '8', '--p-rounds', '6',
            '--fft-workers', str(C['fft_workers']), '--score-mode', 'current',
            '--smooth-weight', '0.5', '--patch-grid', '5', '5', '--no-intermediates',
            '--kernel-global', 'template', '--kernel-patch', 'template', '--df-init', 'auto',
            '--beff-nbins', '3200', '--beff-bin-mode', 'k', '--beff-nsec', '12',
            '--beff-n-period', '1.0', '--beff-step-frac', '0.25', '--beff-zmin', '2.0',
            '--beff-guard', 'bad', '--beff-guard-val', '-1000.0',
            '--beff-band-lo', str(1.0 / 150.0), '--beff-band-hi', '0.25',
            '--outlier-realign', '0', '--patch-size-rule', '0', '--kernel-energy', 'off',
            '--output-bin', str(g['output_bin'])]
    t0 = time.time()
    r2 = subprocess.run(cmd2, cwd=HERE, capture_output=True, text=True,
                        encoding='utf-8', errors='replace')
    res['phase2'] = dict(rc=r2.returncode, wall_s=round(time.time() - t0, 1))
    if r2.returncode == 0:
        res['phase2']['profile'] = _agg(os.path.join(wd, 'prof2.out'), P2_BUCKETS)
    with open(os.path.join(wd, 'prof2_stdout.log'), 'w', encoding='utf-8') as f:
        f.write(r2.stdout + '\n--- stderr ---\n' + r2.stderr)

    # ── phase3（cProfile 子进程；输入 = 刚生成的 sp 三件套 + 基线 xcf_info）──
    import shutil
    shutil.copy(os.path.join(b3wd, f'{uid}_xcf_info.json'),
                os.path.join(wd, f'{uid}_xcf_info.json'))
    cmd3 = [PY, '-m', 'cProfile', '-o', os.path.join(wd, 'prof3.out'),
            os.path.join(HERE, 'p23_refine.py'), uid, s1,
            os.path.join(wd, f'{uid}_sp_global.npy'),
            os.path.join(wd, f'{uid}_sp_patch.npy'),
            os.path.join(wd, f'{uid}_patch_centers_xcf.npy'),
            wd, '--output-bin', str(g['output_bin']), '--pixel-size', str(g['raw_px']),
            '--multi-proc', '1', '--fft-workers', str(C['fft_workers']),
            '--stride', '16', '--block', '512', '--field-dtype', 'float32',
            '--check-field', '0', '--no-intermediates']
    t0 = time.time()
    r3 = subprocess.run(cmd3, cwd=HERE, capture_output=True, text=True,
                        encoding='utf-8', errors='replace')
    res['phase3'] = dict(rc=r3.returncode, wall_s=round(time.time() - t0, 1))
    if r3.returncode == 0:
        res['phase3']['profile'] = _agg(os.path.join(wd, 'prof3.out'), P3_BUCKETS)
        mrc = os.path.join(wd, f'{uid}_aligned.mrc')
        res['phase3']['mrc_md5'] = md5_file(mrc)
        res['phase3']['baseline_mrc_md5'] = md5_file(os.path.join(b3wd, f'{uid}_S4_output.mrc'))
        res['phase3']['md5_eq_baseline'] = (res['phase3']['mrc_md5']
                                            == res['phase3']['baseline_mrc_md5'])
    with open(os.path.join(wd, 'prof3_stdout.log'), 'w', encoding='utf-8') as f:
        f.write(r3.stdout + '\n--- stderr ---\n' + r3.stderr)

    with open(os.path.join(HERE, 'profile_full.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='micro', choices=['micro', 'full'])
    ap.add_argument('--uid', default=UID)
    a = ap.parse_args()
    if a.mode == 'micro':
        run_micro()
    else:
        run_full(a.uid)


if __name__ == '__main__':
    main()
