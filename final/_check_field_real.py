#!/usr/bin/env python3
""" _check_field_real.py — 在**真实位移**上量化 stride=16 + float32 的位移场误差与取整不一致率。

模板全分辨率 float64 场只算一次，然后对 float64/float32 两种场各比一次。
（这就是棒 2 §2.1 里 `--check-field 1` 的复现，用于替代/核对棒 2 记录的 3.62e-02 px / 6.90e-04。）

用法：python _check_field_real.py 170sets [tag]
"""
import os, sys, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cfg
import RefineCPU_phase3_run_02_v02_fast as F3


def main():
    g = _cfg.get(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else 'f32'
    ds, uid = g['dataset'], g['uid']
    wd = os.path.join(_cfg.DEV, 'work', tag, f"{ds}_{uid}")
    s1 = os.path.join(_cfg.DEV, 'work', 's1', f"{ds}_{uid}.npy")
    nF, H, W = np.load(s1, mmap_mode='r').shape
    sp_p = np.load(os.path.join(wd, f'{uid}_sp_patch.npy'))
    pc = np.load(os.path.join(wd, f'{uid}_patch_centers_xcf.npy'))
    xb = json.load(open(os.path.join(wd, f'{uid}_xcf_info.json')))['xb']
    centers_raw = (pc * xb); bad = np.zeros(sp_p.shape[1], bool)
    shifts = sp_p[0] * xb
    print(f"{ds}/{uid} HxW={H}x{W} xb={xb:.4f} frame=0 nPatches={len(bad)}", flush=True)

    t0 = time.time()
    xx = np.arange(W, dtype=np.float32); yy = np.arange(H, dtype=np.float32)[:, None]
    sx = np.zeros((H, W), np.float64); sy = np.zeros((H, W), np.float64); wa = np.zeros((H, W), np.float64)
    for pi in range(len(bad)):
        if bad[pi]:
            continue
        cx, cy = centers_raw[pi]
        dx = (xx - cx) / W; dy = (yy - cy) / H
        d2 = dx * dx + dy * dy; m = d2 < 0.36
        w = np.where(m, np.exp(-100.0 * np.sqrt(d2, where=m)), 0.0)
        sx += w * shifts[pi, 0]; sy += w * shifts[pi, 1]; wa += w
    shx = np.divide(sx, wa, out=np.zeros_like(sx), where=wa > 0)
    shy = np.divide(sy, wa, out=np.zeros_like(sy), where=wa > 0)
    print(f"  [模板全分辨率 float64 场] {time.time()-t0:.1f}s  w>0 覆盖 {100.0*(wa>0).mean():.2f}%", flush=True)
    ix_r = np.clip(np.round(xx[None, :] - shx).astype(np.int32), 0, W - 1)
    iy_r = np.clip(np.round(yy + 0 - shy).astype(np.int32), 0, H - 1)

    for fdtype in (np.float64, np.float32):
        pf = F3.PatchField(W, H, centers_raw, bad, stride=16, fdtype=fdtype)
        fx, fy = pf.field_full(shifts)
        ix_n = np.clip(np.round(xx[None, :] - fx).astype(np.int32), 0, W - 1)
        iy_n = np.clip(np.round(yy + 0 - fy).astype(np.int32), 0, H - 1)
        mism = float(((ix_r != ix_n) | (iy_r != iy_n)).mean())
        print(f"  [PatchField stride=16 {np.dtype(fdtype).name}] max|dshx|={np.abs(fx-shx).max():.3e} "
              f"max|dshy|={np.abs(fy-shy).max():.3e} idx_mismatch={mism:.3e} ({100*mism:.4f}%)", flush=True)
        del pf, fx, fy


if __name__ == '__main__':
    main()
