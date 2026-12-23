#!/usr/bin/env python3
""" _selftest.py — 数值等价性自检（小尺寸合成输入，几秒内跑完）

四项：
  A. PatchField.correct  vs  模板 mGCorrect3D_lowmem
     · stride=1  → 应逐点一致（证明粗网格+插值框架本身是恒等变换）
     · stride=16 → 给出 max|Δ位移场| 与取整后索引不一致率（量化近似）
     · check=True → assert src[iy*W+ix] == frame[iy, ix]（1D 展平索引与 2D 高级索引逐元素相同）
  B. RampCropped.apply(fourier_crop(ff))  vs  模板 fourier_crop(Phase3Shifter.shift(ff))
     · 多个 (sx,sy)、多个 output_bin —— 验证「斜坡搬到 FourierCrop 之后」的频点对齐
  C. correct_global_from_xf  vs  模板 correct_global（复用 xf 只差常数因子 bin2_H*bin2_W）
  D. PhaseShifterFast.shift  vs  模板 PhaseShifter.shift（外积 vs 网格 cos/sin）

运行：C:/Python311/python.exe dev/_selftest.py
"""
import os, sys, time
import numpy as np

DEV = os.path.dirname(os.path.abspath(__file__))
TMPL = r"C:\Users\Administrator\Desktop\MotionPS_20260921\data\Template\P23_nbins_03_v03\codes"
sys.path.insert(0, DEV)
sys.path.insert(0, TMPL)

import RefineCPU_P23_v8_ablation_SNR_plus_02_v02 as P23
import RefineCPU_phase3_run_02_v02_fast as F3
import RefineCPU_phase2_run_02_v02_smooth_patch_fast as F2
import RefineCPU_phase2_run_02_v02_smooth_patch as T2   # 模板 Phase2（只读导入）

rng = np.random.default_rng(20260922)
LOG = []


def log(s):
    print(s, flush=True)
    LOG.append(s)


# ══════════════════════════════════════════════════════════════
# A. PatchField vs mGCorrect3D_lowmem
# ══════════════════════════════════════════════════════════════
def test_A(H=256, W=384, nP=25, seed=1):
    log("\n=== A. PatchField vs 模板 mGCorrect3D_lowmem ===")
    r = np.random.default_rng(seed)
    frame = (r.random((H, W)) * 255).astype(np.float32)
    # 5x5 patch 中心（模拟模板 compute_patch_centers 的归一化位置）+ 小随机位移
    xs = (np.arange(5) + 0.5) * W / 5.0
    ys = (np.arange(5) + 0.5) * H / 5.0
    cx, cy = np.meshgrid(xs, ys)
    centers = np.stack([cx.ravel(), cy.ravel()], axis=1).astype(np.float64)
    shifts = (r.standard_normal((25, 2)) * 1.2).astype(np.float64)
    bad = np.zeros(nP, bool)

    ref = F3.mGCorrect3D_lowmem(frame, shifts, centers, bad, W, H)

    _field_check(H, W, centers, shifts, ref, frame, blocks=(64, 128, 100000), strides=(1, 2, 16),
                 fdtypes=(np.float64, np.float32))
    return True


def _field_check(H, W, centers, shifts, ref, frame, blocks, strides, fdtypes):
    xx = np.arange(W, dtype=np.float32); yy = np.arange(H, dtype=np.float32)[:, None]
    sx = np.zeros((H, W)); sy = np.zeros((H, W)); wa = np.zeros((H, W))
    for pi in range(len(centers)):
        cx_, cy_ = centers[pi]
        dx = (xx - cx_) / W; dy = (yy - cy_) / H
        d2 = dx * dx + dy * dy; m = d2 < 0.36
        w = np.where(m, np.exp(-100.0 * np.sqrt(d2, where=m)), 0.0)
        sx += w * shifts[pi, 0]; sy += w * shifts[pi, 1]; wa += w
    shx = np.divide(sx, wa, out=np.zeros_like(sx), where=wa > 0)
    shy = np.divide(sy, wa, out=np.zeros_like(sy), where=wa > 0)
    ix_r = np.clip(np.round(xx[None, :] - shx).astype(np.int32), 0, W - 1)
    iy_r = np.clip(np.round(yy + 0 - shy).astype(np.int32), 0, H - 1)
    for fdtype in fdtypes:
        for stride in strides:
            pf = F3.PatchField(W, H, centers, np.zeros(len(centers), bool), stride=stride, fdtype=fdtype)
            fx, fy = pf.field_full(shifts)
            ix_n = np.clip(np.round(xx[None, :] - fx).astype(np.int32), 0, W - 1)
            iy_n = np.clip(np.round(yy + 0 - fy).astype(np.int32), 0, H - 1)
            mism = float(((ix_r != ix_n) | (iy_r != iy_n)).mean())
            out = pf.correct(frame, shifts, block=blocks[0])
            d = np.abs(out - ref)
            log(f"  fdtype={np.dtype(fdtype).name:8s} stride={stride:2d}: max|dsh|="
                f"{max(np.abs(fx-shx).max(), np.abs(fy-shy).max()):.3e} idx_mismatch={mism:.3e}  "
                f"out vs 模板: max|d|={d.max():.3e} n_diff={(d>0).sum()}/{d.size}")
    # block 无关性
    pf = F3.PatchField(W, H, centers, np.zeros(len(centers), bool), stride=strides[-1])
    prev = None
    for block in blocks:
        out = pf.correct(frame, shifts, block=block, check=True)
        log(f"  stride={strides[-1]} block={block}: sum={float(out.sum()):.6e} "
            f"{'（与上一 block 相同）' if prev is not None and np.array_equal(out, prev) else ''}")
        prev = out


# ══════════════════════════════════════════════════════════════
# B. RampCropped vs Phase3Shifter + fourier_crop
# ══════════════════════════════════════════════════════════════
def test_B(H=256, W=384):
    log("\n=== B. RampCropped.apply(fourier_crop(ff)) vs fourier_crop(Phase3Shifter.shift(ff)) ===")
    r = np.random.default_rng(7)
    x = r.standard_normal((H, W)).astype(np.float32)
    ff = P23.fft_rfft2(x, workers=1).astype(np.complex64)
    in_cmpX = W // 2 + 1; in_cmpY = H
    sh_old = F3.Phase3Shifter(H, W)
    for out_bin in (1, 2, 4):
        outW = W // out_bin; outH = H // out_bin
        out_cmpX = outW // 2 + 1; out_cmpY = outH
        rc = F3.RampCropped(in_cmpY, in_cmpX, out_cmpX, out_cmpY)
        for (sx, sy) in [(0.0, 0.0), (3.18, -2.4), (-0.5, 0.5), (7.03, 7.03)]:
            a = F3.fourier_crop(sh_old.shift(ff, sx, sy), in_cmpX, in_cmpY, out_cmpX, out_cmpY)
            b = rc.apply(F3.fourier_crop(ff, in_cmpX, in_cmpY, out_cmpX, out_cmpY), sx, sy)
            d = np.abs(a - b)
            sc = np.abs(a).max()
            log(f"  out_bin={out_bin} (sx,sy)=({sx},{sy}): max|d|={d.max():.3e} rel={d.max()/sc:.3e}")
    return True


# ══════════════════════════════════════════════════════════════
# C. correct_global_from_xf vs 模板 correct_global
# ══════════════════════════════════════════════════════════════
def test_C(H=128, W=192, n=4):
    log("\n=== C. correct_global_from_xf vs 模板 correct_global ===")
    r = np.random.default_rng(11)
    frames = r.standard_normal((n, H, W)).astype(np.float32)
    bin2_H, bin2_W = H // 2, W // 2
    cxH, xW = 48, 96; cxX = xW // 2 + 1
    sp = (r.standard_normal((n, 2)) * 2).astype(np.float64)
    shifter = P23.PhaseShifter(cxX, cxH)

    gc_old = T2.correct_global(frames, sp, cxH, xW, cxX, shifter=shifter, fft_workers=1)

    fb = ((frames[:, ::2, ::2] + frames[:, 1::2, ::2] + frames[:, ::2, 1::2] + frames[:, 1::2, 1::2]) * 0.25).astype(np.float32)
    xf = np.zeros((n, cxH, cxX), np.complex64)
    for i in range(n):
        ff = P23.fft_rfft2(fb[i], workers=1) / float(bin2_H * bin2_W)
        rr = np.zeros((cxH, cxX), np.complex64)
        cH = min(cxH // 2, ff.shape[0] // 2); cX = min(cxX, ff.shape[1])
        rr[:cH, :cX] = ff[:cH, :cX]
        if cxH - cH > 0 and ff.shape[0] - cH > 0: rr[cxH - cH:, :cX] = ff[ff.shape[0] - cH:, :cX]
        xf[i] = rr
    gc_new = F2.correct_global_from_xf(xf, sp, cxH, xW, shifter, fft_workers=1, norm_bin2=float(bin2_H * bin2_W))
    d = np.abs(gc_new - gc_old)
    log(f"  max|d|={d.max():.3e} rel={d.max()/np.abs(gc_old).max():.3e}")
    return True


# ══════════════════════════════════════════════════════════════
# D. PhaseShifterFast.shift vs 模板 PhaseShifter.shift
# ══════════════════════════════════════════════════════════════
def test_D():
    log("\n=== D. PhaseShifterFast.shift vs 模板 PhaseShifter.shift ===")
    r = np.random.default_rng(5)
    for (cxH, cxX) in [(1064, 750), (212, 149), (64, 33)]:
        x = (r.standard_normal((cxH, cxX)) + 1j * r.standard_normal((cxH, cxX))).astype(np.complex64)
        old = P23.PhaseShifter(cxX, cxH); new = F2.PhaseShifterFast(cxX, cxH)
        for (sx, sy) in [(0.0, 0.0), (3.18, -2.4), (1e-3, 1e-3)]:
            a = old.shift(x, sx, sy); b = new.shift(x, sx, sy)
            d = np.abs(a - b) / (np.abs(a).max() + 1e-30)
            log(f"  ({cxH},{cxX}) (sx,sy)=({sx},{sy}): max rel|d|={d.max():.3e}")
    return True


def test_A2(H=256, W=384, nP=25, seed=3):
    """A2：位移场**光滑**（随 patch 中心线性变化）时，stride=16 的取整不一致率。

    ★ 说明：小合成图的「patch 间距 / stride」= 77/16 ≈ 4.8，
      而真实 0398 是 2304/16 = 144（粗网格密 30 倍）。
      所以小图上的随机位移场（A 组）是**远严于现实**的坏情形；
      A2 给出「场光滑」时的量级，A 组给出「场剧烈变化」时的上界。
    """
    log("\n=== A2. PatchField stride=16，位移场随 patch 中心线性变化（光滑）===")
    r = np.random.default_rng(seed)
    frame = (r.random((H, W)) * 255).astype(np.float32)
    xs = (np.arange(5) + 0.5) * W / 5.0
    ys = (np.arange(5) + 0.5) * H / 5.0
    cx, cy = np.meshgrid(xs, ys)
    centers = np.stack([cx.ravel(), cy.ravel()], axis=1).astype(np.float64)
    g = r.standard_normal((2, 2)) * 3.0
    shifts = np.stack([g[0, 0] + g[1, 0] * (centers[:, 0] / W - 0.5),
                       g[0, 1] + g[1, 1] * (centers[:, 1] / H - 0.5)], axis=1)
    bad = np.zeros(nP, bool)
    ref = F3.mGCorrect3D_lowmem(frame, shifts, centers, bad, W, H)
    xx = np.arange(W, dtype=np.float32); yy = np.arange(H, dtype=np.float32)[:, None]
    sx = np.zeros((H, W)); sy = np.zeros((H, W)); wa = np.zeros((H, W))
    for pi in range(nP):
        cx_, cy_ = centers[pi]
        dx = (xx - cx_) / W; dy = (yy - cy_) / H
        d2 = dx * dx + dy * dy; m = d2 < 0.36
        w = np.where(m, np.exp(-100.0 * np.sqrt(d2, where=m)), 0.0)
        sx += w * shifts[pi, 0]; sy += w * shifts[pi, 1]; wa += w
    shx = np.divide(sx, wa, out=np.zeros_like(sx), where=wa > 0)
    shy = np.divide(sy, wa, out=np.zeros_like(sy), where=wa > 0)
    for stride in (2, 4, 8, 16):
        pf = F3.PatchField(W, H, centers, bad, stride=stride)
        fx, fy = pf.field_full(shifts)
        out = pf.correct(frame, shifts, block=64)
        d = np.abs(out - ref)
        log(f"  stride={stride:2d}: max|dshx|={np.abs(fx-shx).max():.2e} "
            f"n_diff={(d>0).sum()}/{d.size} ({100.0*(d>0).mean():.3f}%)  shift_sigma={shifts.std():.2f}px")
    return True


if __name__ == '__main__':
    t0 = time.time()
    np.errstate(all='ignore').__enter__()
    import warnings
    warnings.filterwarnings('ignore')
    test_A(); test_A2(); test_B(); test_C(); test_D()
    log(f"\n[self-test] done in {time.time()-t0:.1f}s")
    out = os.path.join(DEV, 'work')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'selftest.log'), 'w', encoding='utf-8') as f:
        f.write("\n".join(LOG) + "\n")
