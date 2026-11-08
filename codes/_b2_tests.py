#!/usr/bin/env python3
""" _b2_tests.py — S1 预处理自测试（全部本地小样本；不跑 phase2/3，不触集群）。

五项测试：
  T1 默认逐位：本地数据根下最小的 tif，旧版（v0 参照）与新 p23_prep 各跑一次，
     输出 npy md5 相同。v0 参照 = 本文件内嵌的旧版 _s1prep.py 全文（测试夹具，原文不动），
     先用 codes_md5_manifest.txt 中的 md5（V0_MD5）自校验，再写临时目录执行。
  T2 tif→mrc 往返：该 tif 分别转成 mode 2(float32) 与 mode 6(uint16) mrc
     （转换写头函数 _write_mrc 在本文件内），经新 p23_prep 读回，
     输出与读 tif 的 npy 数值逐元素相等（dtype 一致性一并核对）。
  T3 gain 形状校验：形状不符的假 gain → 必须报错退出；形状一致的 gain（全 1.0）
     → 输出与无 gain 逐字节相同；gain=2.0 → 数值翻倍且 dtype 不变
     （对无溢出像素用 uint16 独立核对翻倍；溢出像素仅要求不改变 dtype）。
  T4 throw/skip：throw=2/skip=3，帧数 = 原帧数先减 2（throw）再按通用运动校正语义
     「每 3 帧跳过 1 帧」（在 throw 之后重新编号的序列上保留 i%3!=0）减少；
     保留帧内容与全量 npy 对应源帧逐位相同。
  T5 gain_rot/flip/throw/skip 参数位：显式传默认值与不传，输出逐字节相同。

用法：python _b2_tests.py [--keep]   （--keep 保留临时目录供排查；默认测完即删）
"""
import os
import sys
import glob
import json
import hashlib
import shutil
import struct
import argparse
import subprocess
import tempfile
import numpy as np

DEV = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = r"C:\Users\Administrator\Desktop\MotionPS_20260921\data"
PY = "C:/Python311/python.exe" if os.path.isfile("C:/Python311/python.exe") else sys.executable

# 原始（棒 2 改前）_s1prep.py 的 md5 —— 来源 codes_md5_manifest.txt
V0_MD5 = "534b6bdead786a20627a4ee41f3b5b57"

# ↓↓↓ 原始 _s1prep.py 全文（逐字节参照；md5 必须等于 V0_MD5 才可用作 T1 基准） ↓↓↓
V0_SOURCE = '''#!/usr/bin/env python3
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
'''
# ↑↑↑ 原始 _s1prep.py 全文结束 ↑↑↑

S1PREP = os.path.join(DEV, 'p23_prep.py')
RESULTS = []


def report(tid, ok, detail):
    RESULTS.append((tid, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {tid}: {detail}", flush=True)


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def find_smallest_tif():
    """在数据根 4 个数据集的 Movies 目录里找最小 tif。"""
    best = None
    for ds in ('170sets', 'EMPIAR_10655', 'EMPIAR_11170', 'EMPIAR_10204'):
        for p in glob.glob(os.path.join(DATA_ROOT, ds, 'Movies', '*.tif')):
            sz = os.path.getsize(p)
            if best is None or sz < best[0]:
                best = (sz, p)
    if best is None:
        raise SystemExit(f"[b2_tests] 数据根下未找到 tif: {DATA_ROOT}")
    return best[1]


def run_s1prep(script, src, out, *extra, expect_fail=False):
    """跑指定 S1 prep 脚本（script）→ out；expect_fail=True 时要求非零退出并返回 stderr。"""
    cmd = [PY, '-u', script, src, out, *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                       errors='replace', cwd=DEV)
    if expect_fail:
        if r.returncode == 0:
            raise AssertionError(f"预期报错退出但成功: {' '.join(cmd)}")
        return r.stderr + r.stdout
    if r.returncode != 0:
        raise AssertionError(f"S1 prep 失败 rc={r.returncode}: {' '.join(cmd)}\n"
                             f"{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def _write_mrc(path, arr, mode):
    """把 (nz,ny,nx) uint8/uint16/float32 数组写成标准轴序（mapc=1,mapr=2,maps=3）
    的 MRC 2014 文件（小端；仅 T2 往返测试用）。"""
    nz, ny, nx = arr.shape
    h = bytearray(1024)
    struct.pack_into('<3i', h, 0, nx, ny, nz)
    struct.pack_into('<i', h, 12, mode)
    struct.pack_into('<3i', h, 24, nx, ny, nz)          # mx,my,mz
    struct.pack_into('<3f', h, 36, 1.0, 1.0, 1.0)       # cella
    struct.pack_into('<3i', h, 64, 1, 2, 3)             # mapc,mapr,maps
    struct.pack_into('<fff', h, 76, float(arr.min()), float(arr.max()), float(arr.mean()))
    struct.pack_into('<i', h, 92, 0)                    # nsymbt
    struct.pack_into('<3f', h, 196, 0.0, 0.0, 0.0)      # origin
    h[208:212] = b'MAP '
    h[212:216] = b'\x44\x41\x00\x00'                    # machst little-endian
    struct.pack_into('<f', h, 216, float(arr.std()))    # rms
    struct.pack_into('<i', h, 220, 1)                   # nlabl
    with open(path, 'wb') as f:
        f.write(h)
        f.write(np.ascontiguousarray(arr).tobytes())


def npy_info(path):
    a = np.load(path, mmap_mode='r')
    return a.shape, a.dtype


def frames_equal(a, b):
    """两个 (n,H,W) memmap 逐帧逐元素比较（控内存）。"""
    if a.shape != b.shape:
        return False
    for i in range(a.shape[0]):
        if not np.array_equal(a[i], b[i]):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', action='store_true', help='保留临时目录（排查用）')
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix='b2test_')
    print(f"[b2_tests] 临时目录: {tmp}\n"
          f"[b2_tests] 解释器: {PY}\n", flush=True)
    try:
        # ── v0 参照自校验 + 落盘 ──
        v0_path = os.path.join(tmp, '_s1prep_v0.py')
        with open(v0_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(V0_SOURCE)
        v0_md5 = md5_file(v0_path)
        if v0_md5 != V0_MD5:
            raise SystemExit(f"[b2_tests] 内嵌 v0 参照 md5={v0_md5} != 清单 {V0_MD5}，"
                             f"T1 基准不可信，终止")
        print(f"[b2_tests] v0 参照自校验 OK（md5={v0_md5}，与 codes_md5_manifest.txt 一致）\n", flush=True)

        sample = find_smallest_tif()
        print(f"[b2_tests] 样本（最小 tif）: {sample} ({os.path.getsize(sample)/1e6:.1f} MB)\n", flush=True)

        # ══ T1 默认逐位 ══
        out_v0 = os.path.join(tmp, 'T1_v0.npy')
        out_new = os.path.join(tmp, 'T1_new.npy')
        run_s1prep(v0_path, sample, out_v0)
        run_s1prep(S1PREP, sample, out_new)
        m_v0, m_new = md5_file(out_v0), md5_file(out_new)
        shape, dtype = npy_info(out_new)
        report('T1 默认逐位', m_v0 == m_new,
               f"样本={os.path.basename(sample)} shape={shape} dtype={dtype} "
               f"md5(v0)={m_v0} md5(new)={m_new} {'==' if m_v0 == m_new else '!='}")

        ref = np.load(out_new, mmap_mode='r')
        n, H, W = ref.shape

        # ══ T2 tif→mrc 往返（mode 2 float32 / mode 6 uint16）══
        for mode, t_dtype in ((2, np.float32), (6, np.uint16)):
            mrc_path = os.path.join(tmp, f'T2_mode{mode}.mrc')
            # 整卷 astype 后写 mrc（样本 40 帧 uint8；float32 卷 ≈ 3.8 GB，可承受）
            full = np.asarray(ref).astype(t_dtype)
            _write_mrc(mrc_path, full, mode)
            del full
            out_m = os.path.join(tmp, f'T2_mode{mode}_new.npy')
            run_s1prep(S1PREP, mrc_path, out_m)
            got = np.load(out_m, mmap_mode='r')
            vals_eq = frames_equal(got, _as_typed(ref, t_dtype))
            # dtype 一致性：读 mrc 的输出 dtype 必须等于 mrc mode 对应 dtype
            dtype_ok = got.dtype == np.dtype(t_dtype)
            extra = ''
            if got.dtype == ref.dtype:
                mm_g, mm_r = md5_file(out_m), md5_file(out_new)
                extra = f"（dtype 同 tif：md5 {'==' if mm_g == mm_r else '!='}）"
            report(f'T2 tif→mrc 往返 mode={mode}',
                   vals_eq and dtype_ok,
                   f"mrc dtype={got.dtype} shape={got.shape} 逐元素相等={vals_eq} "
                   f"dtype 一致={dtype_ok} {extra}")
            del got

        # ══ T3 gain 形状校验 ══
        import tifffile
        # 3a 形状不符 → 必须报错退出
        p_bad = os.path.join(tmp, 'gain_bad.tif')
        tifffile.imwrite(p_bad, np.zeros((H, W - 1), dtype=np.float32))
        err = run_s1prep(S1PREP, sample, os.path.join(tmp, 'T3a.npy'),
                         '--gain', p_bad, expect_fail=True)
        ok3a = ('gain 形状' in err) and ('不一致' in err)
        report('T3a gain 形状不符报错', ok3a,
               f"形状 ({H},{W-1}) vs 帧 ({H},{W}) → rc!=0，消息含形状校验: {ok3a}")
        # 3b 全 1.0 gain → 逐字节相同
        p_g1 = os.path.join(tmp, 'gain_1.tif')
        tifffile.imwrite(p_g1, np.ones((H, W), dtype=np.float32))
        out_g1 = os.path.join(tmp, 'T3b.npy')
        run_s1prep(S1PREP, sample, out_g1, '--gain', p_g1)
        m_g1 = md5_file(out_g1)
        report('T3b gain=1.0 逐字节不变', m_g1 == m_new,
               f"md5(gain1)={m_g1} {'==' if m_g1 == m_new else '!='} md5(new)={m_new} "
               f"dtype={npy_info(out_g1)[1]}")
        # 3c gain=2.0 → 翻倍且 dtype 不变
        p_g2 = os.path.join(tmp, 'gain_2.tif')
        tifffile.imwrite(p_g2, np.full((H, W), 2.0, dtype=np.float32))
        out_g2 = os.path.join(tmp, 'T3c.npy')
        run_s1prep(S1PREP, sample, out_g2, '--gain', p_g2)
        got2 = np.load(out_g2, mmap_mode='r')
        dtype_ok = got2.dtype == ref.dtype
        maxv = int(np.asarray(ref[0]).max())
        overflow_possible = maxv > 127 if ref.dtype == np.uint8 else maxv > 32767
        dbl_ok = True
        for i in range(got2.shape[0]):
            r_i = np.asarray(ref[i]).astype(np.uint32) * 2
            safe = r_i <= np.iinfo(ref.dtype).max
            if not np.array_equal(got2[i].astype(np.uint32)[safe], r_i[safe]):
                dbl_ok = False
                break
        changed = md5_file(out_g2) != m_new
        report('T3c gain=2.0 翻倍且 dtype 不变', dbl_ok and dtype_ok and changed,
               f"dtype={got2.dtype}（原 {ref.dtype}）无溢出像素逐像素×2相符={dbl_ok} "
               f"帧0像素max={maxv}（溢出可能={overflow_possible}）输出有变化={changed}")
        del got2

        # ══ T4 throw=2 / skip=3（通用运动校正语义）══
        # 语义：先丢最前 2 帧；再在重新编号序列 k=0..M-1（M=n-2）上保留 k%3!=0。
        # 期望帧数 = M - ceil(M/3)。
        out_ts = os.path.join(tmp, 'T4.npy')
        run_s1prep(S1PREP, sample, out_ts, '--throw', '2', '--skip', '3')
        got = np.load(out_ts, mmap_mode='r')
        M4 = n - 2
        kept_src = [2 + k for k in range(M4) if (k % 3) != 0]   # 源帧号
        n_expect = M4 - (M4 + 2) // 3
        shape_ok = got.shape == (n_expect, H, W)
        content_ok = shape_ok and all(
            np.array_equal(got[j], ref[kept_src[j]]) for j in range(n_expect))
        report('T4 throw=2 skip=3',
               shape_ok and content_ok,
               f"原 {n} 帧 → throw2 后 {M4} 帧 → skip3 保留 {n_expect} 帧 "
               f"（实测 {got.shape[0]}）；源帧号前 5={kept_src[:5]}；内容逐位一致={content_ok}")
        del got

        # ══ T5 参数位：显式默认 vs 不传 ══
        out_t5 = os.path.join(tmp, 'T5.npy')
        run_s1prep(S1PREP, sample, out_t5,
                   '--input-format', 'auto', '--gain-rot', '0',
                   '--gain-flip', 'none', '--throw', '0', '--skip', '0')
        m_t5 = md5_file(out_t5)
        report('T5 默认参数位逐字节不变', m_t5 == m_new,
               f"显式传 5 个默认值 md5={m_t5} {'==' if m_t5 == m_new else '!='} "
               f"不传 md5={m_new}")

        # ── 汇总 ──
        n_ok = sum(1 for _, ok, _ in RESULTS if ok)
        print(f"\n===== _b2_tests 汇总：{n_ok}/{len(RESULTS)} PASS =====", flush=True)
        if n_ok != len(RESULTS):
            sys.exit(1)
    finally:
        if args.keep:
            print(f"[b2_tests] 临时目录保留: {tmp}", flush=True)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def _as_typed(ref, t_dtype):
    """逐帧把 ref 转 t_dtype 的惰性比较器（用 memmap 避免整卷复制）。"""
    return _TypedView(ref, t_dtype)


class _TypedView:
    def __init__(self, ref, t_dtype):
        self.ref = ref
        self.t_dtype = t_dtype
        self.shape = ref.shape
        self.dtype = np.dtype(t_dtype)

    def __getitem__(self, i):
        return self.ref[i].astype(self.t_dtype)


if __name__ == '__main__':
    main()
