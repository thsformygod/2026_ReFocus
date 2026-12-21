#!/usr/bin/env python3
""" _bench_p3.py — 单帧基准：PatchField.correct 的耗时随 block / 场 dtype 的变化。

只读已跑出的 Phase2 位移（work/<tag>/<ds>_<uid>/<uid>_sp_patch.npy）与 S1 npy，
不写任何数据集的 Movies/MotionCorrected/Sidecar。

用法：python _bench_p3.py <dataset> [--tag run] [--frames 2] [--rep 1]
"""
import os, sys, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cfg
import RefineCPU_phase3_run_02_v02_fast as F3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--tag', default='run')
    ap.add_argument('--frames', type=int, default=2)
    ap.add_argument('--stride', type=int, default=16)
    args = ap.parse_args()

    g = _cfg.get(args.dataset)
    ds, uid = g['dataset'], g['uid']
    wd = os.path.join(_cfg.DEV, 'work', args.tag, f"{ds}_{uid}")
    s1 = os.path.join(_cfg.DEV, 'work', args.tag, 's1', f"{ds}_{uid}.npy")
    frames = np.load(s1, mmap_mode='r')
    nF, H, W = frames.shape
    sp_g = np.load(os.path.join(wd, f'{uid}_sp_global.npy'))
    sp_p = np.load(os.path.join(wd, f'{uid}_sp_patch.npy'))
    pc = np.load(os.path.join(wd, f'{uid}_patch_centers_xcf.npy'))
    import json
    xb = json.load(open(os.path.join(wd, f'{uid}_xcf_info.json')))['xb']
    sp_p_raw = sp_p * xb; centers_raw = pc * xb
    bad = np.zeros(sp_p.shape[1], bool)
    print(f"{ds}/{uid} {nF}x{H}x{W} dtype={frames.dtype} xb={xb:.4f}", flush=True)

    for fdtype in (np.float64, np.float32):
        for block in (256, 512, 1024, 2048):
            t0 = time.time()
            pf = F3.PatchField(W, H, centers_raw, bad, stride=args.stride, fdtype=fdtype)
            t_build = time.time() - t0
            ts = []
            for i in range(args.frames):
                t = time.time()
                out = pf.correct(frames[i], sp_p_raw[i], block=block)
                ts.append(time.time() - t)
            # 与 float64/block512 基准的逐元素差
            print(f"  fdtype={np.dtype(fdtype).name:8s} block={block:5d}: correct={min(ts):.3f}s/frame "
                  f"build={t_build:.2f}s  out_sum={float(out.sum()):.6e}", flush=True)


if __name__ == '__main__':
    main()
