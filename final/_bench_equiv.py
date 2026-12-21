#!/usr/bin/env python3
""" _bench_equiv.py — §6.1 四条路径的**同机 A/B 实测**（同一帧、同一进程、交替计时）

A/B 对象（全部数学等价，只比实现）：
  1. gather 行块      A=本棒(粗网格先 y 插值再 x 插到全宽)  B=棒2风格(先 x 插得 colx(yHc,W) 再 colx[jb])
  2. 索引数学         A=np.subtract+np.rint(去 temp)         B=np.round(xx-sxb, out=sxb)
  3. RampCropped      A=外积分解                             B=meshgrid + cos/sin
  4. 粗网格权重       A=帧无关预计算 Wmaps + tensordot        B=每帧重算 25 个权重图再累加

用法：python _bench_equiv.py <dataset> [--tag f32] [--rep 3]
"""
import os, sys, time, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cfg
import RefineCPU_phase3_run_02_v02_fast as F3


def timeit(fn, rep):
    ts = []
    for _ in range(rep):
        t = time.time(); r = fn(); ts.append(time.time() - t)
    return min(ts), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset'); ap.add_argument('--tag', default='f32'); ap.add_argument('--rep', type=int, default=3)
    args = ap.parse_args()
    g = _cfg.get(args.dataset); ds, uid = g['dataset'], g['uid']
    wd = os.path.join(_cfg.DEV, 'work', args.tag, f"{ds}_{uid}")
    s1 = os.path.join(_cfg.DEV, 'work', 's1', f"{ds}_{uid}.npy")
    frames = np.load(s1, mmap_mode='r'); nF, H, W = frames.shape
    sp_p = np.load(os.path.join(wd, f'{uid}_sp_patch.npy'))
    pc = np.load(os.path.join(wd, f'{uid}_patch_centers_xcf.npy'))
    xb = json.load(open(os.path.join(wd, f'{uid}_xcf_info.json')))['xb']
    centers_raw = pc * xb; bad = np.zeros(sp_p.shape[1], bool)
    shifts = sp_p[0] * xb
    frame = frames[0]
    print(f"{ds}/{uid} {H}x{W} rep={args.rep}", flush=True)

    pf = F3.PatchField(W, H, centers_raw, bad, stride=16, fdtype=np.float32)
    a, b = pf.field(shifts)

    # ── 1. gather 行块 A/B ──
    def gather_A():        # 本棒：粗网格先 y 插值，再 x 插到全宽
        out = np.empty((H, W), np.float32); src = np.asarray(frame).reshape(-1)
        for y0 in range(0, H, 512):
            y1 = min(H, y0 + 512); jb = pf.j0[y0:y1]; fyb = pf.fy[y0:y1]
            cbx = a[jb] * (1.0 - fyb)[:, None] + a[jb + 1] * fyb[:, None]
            cby = b[jb] * (1.0 - fyb)[:, None] + b[jb + 1] * fyb[:, None]
            sxb = cbx[:, pf.i0] * (1.0 - pf.fx)[None, :] + cbx[:, pf.i0 + 1] * pf.fx[None, :]
            syb = cby[:, pf.i0] * (1.0 - pf.fx)[None, :] + cby[:, pf.i0 + 1] * pf.fx[None, :]
            np.subtract(pf.xx[None, :], sxb, out=sxb); np.rint(sxb, out=sxb); np.clip(sxb, 0.0, W - 1, out=sxb)
            np.subtract(pf.yy[y0:y1, None], syb, out=syb); np.rint(syb, out=syb); np.clip(syb, 0.0, H - 1, out=syb)
            ix = sxb.astype(np.int32); iy = syb.astype(np.int32)
            np.multiply(iy, np.int32(W), out=iy); np.add(iy, ix, out=iy)
            out[y0:y1] = src[iy]
        return out

    def gather_B():        # 棒 2 风格：先 x 插值得 colx(yHc,W)，再按行 colx[jb]
        colx = a[:, pf.i0] * (1.0 - pf.fx)[None, :] + a[:, pf.i0 + 1] * pf.fx[None, :]
        coly = b[:, pf.i0] * (1.0 - pf.fx)[None, :] + b[:, pf.i0 + 1] * pf.fx[None, :]
        out = np.empty((H, W), np.float32); src = np.asarray(frame).reshape(-1)
        for y0 in range(0, H, 512):
            y1 = min(H, y0 + 512); jb = pf.j0[y0:y1]; fyb = pf.fy[y0:y1]
            sxb = colx[jb] * (1.0 - fyb)[:, None] + colx[jb + 1] * fyb[:, None]
            syb = coly[jb] * (1.0 - fyb)[:, None] + coly[jb + 1] * fyb[:, None]
            np.subtract(pf.xx[None, :], sxb, out=sxb); np.rint(sxb, out=sxb); np.clip(sxb, 0.0, W - 1, out=sxb)
            np.subtract(pf.yy[y0:y1, None], syb, out=syb); np.rint(syb, out=syb); np.clip(syb, 0.0, H - 1, out=syb)
            ix = sxb.astype(np.int32); iy = syb.astype(np.int32)
            np.multiply(iy, np.int32(W), out=iy); np.add(iy, ix, out=iy)
            out[y0:y1] = src[iy]
        return out

    tA, rA = timeit(gather_A, args.rep); tB, rB = timeit(gather_B, args.rep)
    print(f"  [1] gather A(本棒)={tA:.3f}s  B(棒2风格)={tB:.3f}s  A/B={tB/tA:.2f}x  "
          f"两者输出相同={np.array_equal(rA, rB)}", flush=True)

    # ── 2. 索引数学 A/B（在同一份 (512,W) float32 上交替）──
    s0 = (a[pf.j0[0:512]] * (1.0 - pf.fy[0:512])[:, None]
          + a[pf.j0[0:512] + 1] * pf.fy[0:512][:, None])
    s0 = (s0[:, pf.i0] * (1.0 - pf.fx)[None, :] + s0[:, pf.i0 + 1] * pf.fx[None, :]).astype(np.float32)

    def math_A():
        s = s0.copy(); np.subtract(pf.xx[None, :], s, out=s); np.rint(s, out=s); np.clip(s, 0.0, W - 1, out=s)
        return s.astype(np.int32)

    def math_B():
        s = s0.copy(); np.round(pf.xx[None, :] - s, out=s); np.clip(s, 0, W - 1, out=s)
        return s.astype(np.int32)
    tA2, rA2 = timeit(math_A, 5 * args.rep); tB2, rB2 = timeit(math_B, 5 * args.rep)
    print(f"  [2] 索引数学 A(subtract+rint)={1000*tA2:.1f}ms  B(np.round)={1000*tB2:.1f}ms  "
          f"A/B={tB2/tA2:.2f}x  两者相同={np.array_equal(rA2, rB2)}", flush=True)

    # ── 3. RampCropped A/B（真实裁剪后形状）──
    outH = H // g['output_bin']; outW = W // g['output_bin']
    out_cmpX = outW // 2 + 1; out_cmpY = outH
    cropped = (np.random.default_rng(0).standard_normal((out_cmpY, out_cmpX))
               + 1j * np.random.default_rng(1).standard_normal((out_cmpY, out_cmpX))).astype(np.complex64)
    rc = F3.RampCropped(H, W // 2 + 1, out_cmpX, out_cmpY)
    sx, sy = float(shifts[0, 0] * xb), float(shifts[0, 1] * xb)

    def ramp_A():
        return rc.apply(cropped.copy(), sx, sy)

    class _RampB(F3.RampCropped):
        def apply(self, cr, sx, sy):
            fX = sx * (2.0 * np.pi / self.W); fY = sy * (2.0 * np.pi / self.H)
            U, V = np.meshgrid(self.U.ravel(), self.V.ravel())       # (out_cmpY,out_cmpX)
            phase = (U * fX + V * fY).astype(np.float32)
            e = np.cos(phase) + 1j * np.sin(phase)
            return (cr * e).astype(np.complex64)
    rb = _RampB(H, W // 2 + 1, out_cmpX, out_cmpY)
    tA3, oA3 = timeit(ramp_A, 10 * args.rep)
    tB3, oB3 = timeit(lambda: rb.apply(cropped.copy(), sx, sy), 10 * args.rep)
    print(f"  [3] Ramp A(外积)={1000*tA3:.2f}ms  B(meshgrid+cos/sin)={1000*tB3:.2f}ms  A/B={tB3/tA3:.2f}x  "
          f"max rel|d|={np.abs(oA3-oB3).max()/np.abs(oB3).max():.2e}", flush=True)

    # ── 4. 粗网格权重 A/B ──
    s = 16; xWc = pf.xWc; yHc = pf.yHc
    gx_c = (np.arange(xWc, dtype=np.float64) * s + (s - 1) * 0.5) / float(W)
    gy_c = (np.arange(yHc, dtype=np.float64) * s + (s - 1) * 0.5) / float(H)
    sh = shifts.astype(np.float64)

    def w_A():        # 预计算 Wmaps + tensordot
        sxg = np.tensordot(sh[:, 0], pf.Wmaps, axes=(0, 0))
        syg = np.tensordot(sh[:, 1], pf.Wmaps, axes=(0, 0))
        return (np.divide(sxg, pf.Wsum, out=np.zeros_like(sxg), where=pf.Wsum > 0),
                np.divide(syg, pf.Wsum, out=np.zeros_like(syg), where=pf.Wsum > 0))

    def w_B():        # 每帧重算 25 个权重图（棒 2 的 coarse_shifts，逐 patch 累加）
        sxa = np.zeros((yHc, xWc)); sya = np.zeros((yHc, xWc)); wa = np.zeros((yHc, xWc))
        for pi in range(len(bad)):
            cx = float(centers_raw[pi, 0]) / float(W); cy = float(centers_raw[pi, 1]) / float(H)
            dx = gx_c - cx; dy = gy_c - cy
            d2 = dx[None, :] ** 2 + dy[:, None] ** 2; m = d2 < 0.36
            w = np.where(m, np.exp(-100.0 * np.sqrt(d2, out=np.ones_like(d2), where=m)), 0.0)
            sxa += w * sh[pi, 0]; sya += w * sh[pi, 1]; wa += w
        return (np.divide(sxa, wa, out=np.zeros_like(sxa), where=wa > 0),
                np.divide(sya, wa, out=np.zeros_like(sya), where=wa > 0))
    tA4, oA4 = timeit(w_A, 10 * args.rep); tB4, oB4 = timeit(w_B, 10 * args.rep)
    print(f"  [4] 粗网格场 A(预计算+tensordot)={1000*tA4:.2f}ms  B(每帧重算)={1000*tB4:.2f}ms  A/B={tB4/tA4:.2f}x  "
          f"max|d|={max(np.abs(oA4[0]-oB4[0]).max(), np.abs(oA4[1]-oB4[1]).max()):.2e}", flush=True)


if __name__ == '__main__':
    main()
