#!/usr/bin/env python3
""" _s1prep.py — Phase1: Movies/*.tif -> 原位深 .npy（uint8/uint16），供 Phase2/3 mmap

与模板的差别：模板 Phase2 用 `np.load(s1_npy)` 一次性载入 float32 全片
（0398 = 15.08 GB / 10655 = 18.9 GB）；本版直接写**原位深**（与 TIFF 逐位相同），
I/O 与内存降 4×（0398 3.77 GB / 10655 4.71 GB），FFT 前才转 float32。
uint8/uint16 -> float32 是**精确**转换（整值可表示），故 S1 数值与 float32 版完全相同。

用法：
  python _s1prep.py <tif> <out.npy> [--dtype uint8|uint16|float32|auto]
"""
import sys, os, time, argparse
import numpy as np
import tifffile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tif')
    ap.add_argument('out_npy')
    ap.add_argument('--dtype', default='auto', choices=['auto', 'uint8', 'uint16', 'float32'])
    args = ap.parse_args()

    t0 = time.time()
    with tifffile.TiffFile(args.tif) as tf:
        n = len(tf.pages)
        p0 = tf.pages[0]
        H, W = p0.shape[-2], p0.shape[-1]
        src_dtype = np.dtype(p0.dtype)
        if args.dtype == 'auto':
            out_dtype = src_dtype
        else:
            out_dtype = np.dtype(args.dtype)
        print(f"[s1prep] {os.path.basename(args.tif)}: {n} frames {H}x{W} src_dtype={src_dtype} "
              f"-> out_dtype={out_dtype}", flush=True)

        arr = np.lib.format.open_memmap(args.out_npy, mode='w+', dtype=out_dtype, shape=(n, H, W))
        t_dec = 0.0
        for i in range(n):
            t = time.time()
            a = tf.pages[i].asarray()
            t_dec += time.time() - t
            if a.shape != (H, W):
                a = a.reshape(H, W)
            arr[i] = a
            if i % 10 == 0 or i == n - 1:
                print(f"  frame {i+1}/{n} ({time.time()-t0:.1f}s)", flush=True)
        arr.flush()
    dt = time.time() - t0
    sz = os.path.getsize(args.out_npy) / 1e9
    print(f"[s1prep] DONE {args.out_npy} {sz:.2f} GB  total={dt:.1f}s (tiff_decode={t_dec:.1f}s, write={dt-t_dec:.1f}s)", flush=True)


if __name__ == '__main__':
    main()
