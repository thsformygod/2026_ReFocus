#!/usr/bin/env python3
""" p23_prep.py — Phase1: Movies/*.tif|.mrc -> 原位深 .npy（uint8/uint16），供 Phase2/3 mmap

与下游 Phase2 的 I/O 约定：Phase2 用 `np.load(s1_npy)` 一次性载入 float32 全片
（0398 = 15.08 GB / 10655 = 18.9 GB）；本模块直接写**原位深**（与 TIFF 逐位相同），
I/O 与内存降 4×（0398 3.77 GB / 10655 4.71 GB），FFT 前才转 float32。
uint8/uint16 -> float32 是**精确**转换（整值可表示），故 S1 数值与 float32 版完全相同。

可选扩展（全部为可选参数，默认值 = 原行为）：
  · --input-format auto|tif|mrc   auto 按扩展名（.mrc/.mrcs/.map/.rec = mrc）
  · --gain <path>  tif/mrc        读入转 float32，形状必须与帧 (H,W) 完全一致，
                                  否则报错退出；逐帧 乘 gain 后**截断回原位深 dtype**
                                  （整型 dtype 用 np.trunc 后 astype；float32 保持）。
                                  默认空 = 不应用（默认路径逐位不变）。
  · --gain-rot <0|90|180|270>     先对 gain 旋转（np.rot90 ×k），默认 0 = 不转
  · --gain-flip <none|lr|ud>      再对 gain 翻转（lr=fliplr, ud=flipud），默认 none = 不翻
  · --throw N                     丢最前 N 帧（默认 0）
  · --skip N                      每 N 帧丢一帧：通用运动校正语义为「每 N 帧跳过 1 帧」，
                                  保留在 throw 之后的**重新编号**序列中下标 i 满足
                                  (i % N) != 0 的帧（N=0 = 不丢；默认 0）
  · --defect <path> [Task36]      坏像素掩膜（对标 mc3 DefectFile/DefectMap；gain 之后、
                                  落盘之前逐帧应用；默认空 = 不应用 = 逐位不变）。
                                  两种格式（按扩展名自动识别）：
                                    ① mrc 掩膜（.mrc/.mrcs/.map/.rec）：单帧 (H,W)，
                                      **非零 = 坏像素**（mc3 DefectMap 语义）；形状必须与
                                      帧完全一致，否则报错退出。
                                    ② txt 坐标列表：每行「col row」单个坏像素，或
                                      「col0 col1 row0 row1」**含两端**的矩形范围
                                      （列在前= x，行在后= y；c0>c1 / r0>r1 时按
                                      min/max 规范化）；'#' 开头行与空行忽略。
                                  修复语义（写明）：坏像素 = 3×3 邻域（越界侧不采样）
                                  内**非坏像素**的中值替代；中值 float32 计算，邻域无
                                  任何好像素时回退为含坏像素的 3×3 邻域中值；写回整型
                                  dtype 用 np.trunc 后 astype（与 --gain 同一截断纪律），
                                  float32 输入保持 float32。掩膜形状与帧不符报错退出。
  默认（不带任何新参数）输出 npy 与旧版逐字节相同。

用法：
  python p23_prep.py <tif_or_mrc> <out.npy> [--dtype uint8|uint16|float32|auto]
                    [--input-format auto|tif|mrc] [--gain <path>]
                    [--gain-rot 0|90|180|270] [--gain-flip none|lr|ud]
                    [--throw N] [--skip N] [--defect <path>]
"""
import sys, os, time, argparse
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _mrc_read

MRC_EXTS = ('.mrc', '.mrcs', '.map', '.rec')


def _die(msg):
    raise SystemExit(f"[s1prep] {msg}")


def _load_gain(path, H, W, rot, flip):
    """读 gain（tif/mrc）-> float32 -> rot -> flip -> 形状校验（必须恰为 (H,W)）。"""
    ext = os.path.splitext(path)[1].lower()
    if ext in MRC_EXTS:
        g = np.asarray(_mrc_read.read_mrc(path))   # (nz,ny,nx)；非 (H,W) 由下方形状校验拒绝
    else:
        with tifffile.TiffFile(path) as tf:
            g = tf.pages[0].asarray()
    g = g.astype(np.float32)          # 精确：整型/float32 值域内无损
    if rot not in (0, 90, 180, 270):
        _die(f"--gain-rot 仅支持 0/90/180/270，得到 {rot}")
    if rot:
        g = np.rot90(g, k=rot // 90)
    if flip == 'lr':
        g = np.fliplr(g)
    elif flip == 'ud':
        g = np.flipud(g)
    elif flip != 'none':
        _die(f"--gain-flip 仅支持 none/lr/ud，得到 {flip!r}")
    if g.shape != (H, W):
        _die(f"gain 形状 {g.shape} 与帧 {(H, W)} 不一致，拒绝执行（--gain {path}）")
    return np.ascontiguousarray(g, dtype=np.float32)


def _apply_gain(a, gain, out_dtype):
    """逐帧乘 gain（float32）后截断回原位深 dtype。

    整型 dtype：np.trunc 后 astype（正数即向下取整，杜绝静默四舍五入）；
    float32：保持 float32 不截断。
    """
    prod = a.astype(np.float32) * gain          # uint8/uint16/int16 -> float32 精确
    if out_dtype == np.float32:
        return prod
    return np.trunc(prod).astype(out_dtype)


def _frame_indices(n, throw, skip):
    """throw/skip 帧选择（通用运动校正语义；返回保留下标的源帧号列表）。

    throw：丢最前 N 帧；skip：在 throw 之后的重新编号序列（k = 0..M-1）上，
    保留下标满足 (k % N) != 0 的帧，即「每 N 帧跳过 1 帧」；N=0 = 不丢。
    """
    if throw < 0:
        _die(f"--throw 必须 >= 0，得到 {throw}")
    if skip < 0:
        _die(f"--skip 必须 >= 0，得到 {skip}")
    seq = list(range(n))
    if throw:
        if throw >= n:
            _die(f"--throw {throw} >= 总帧数 {n}，无帧剩余")
        seq = seq[throw:]
    if skip:
        seq = [j for k, j in enumerate(seq) if (k % skip) != 0]
    if not seq:
        _die("throw/skip 过滤后无帧剩余")
    return seq


# ═══════════════════════════════════════════════════════════════
# [Task36] --defect 坏像素掩膜（对标 mc3 DefectFile txt / DefectMap mrc）
# ═══════════════════════════════════════════════════════════════
def _load_defect(path, H, W):
    """读坏像素掩膜 -> bool (H,W)。mrc 掩膜（非零 = 坏像素）或 txt 坐标列表。

    txt 行格式（语义写明，mc3 DefectFile 约定）：
      · 2 列：「col row」单个坏像素（col=x 列号，row=y 行号，0 基）；
      · 4 列：「col0 col1 row0 row1」**含两端**的矩形范围（全部像素置坏）；
        c0>c1 / r0>r1 按 min/max 规范化（容错，不改变语义）；
      · '#' 开头行与空行忽略；列数非 2/4 报错退出；坐标越界报错退出。
    mrc 掩膜：单帧 (H,W)（nz=1 或直接 2D），**非零 = 坏像素**（mc3 DefectMap
    语义）；形状必须与帧完全一致，否则报错退出。
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in MRC_EXTS:
        m = np.asarray(_mrc_read.read_mrc(path))
        if m.ndim == 3:
            if m.shape[0] != 1:
                _die(f"defect mrc 掩膜 nz={m.shape[0]}（须为单帧 1 或 2D）: {path}")
            m = m[0]
        if m.shape != (H, W):
            _die(f"defect 掩膜形状 {m.shape} 与帧 {(H, W)} 不一致，拒绝执行（--defect {path}）")
        mask = m != 0
        print(f"[s1prep] defect mrc 掩膜: {path}  bad={int(mask.sum())}/{H * W}", flush=True)
        return mask

    mask = np.zeros((H, W), dtype=bool)
    n_pt = n_rect = 0
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            parts = s.replace(',', ' ').split()
            try:
                vals = [int(float(v)) for v in parts]
            except ValueError:
                _die(f"defect txt 第 {ln} 行解析失败（应为整数）: {s!r}")
            if len(vals) == 2:
                c, r = vals
                if not (0 <= c < W and 0 <= r < H):
                    _die(f"defect txt 第 {ln} 行坐标越界 (col={c}, row={r})，帧 {(H, W)}")
                mask[r, c] = True
                n_pt += 1
            elif len(vals) == 4:
                c0, c1, r0, r1 = vals
                c0, c1 = min(c0, c1), max(c0, c1)      # 规范化（含两端）
                r0, r1 = min(r0, r1), max(r0, r1)
                if not (0 <= c0 < W and 0 <= c1 < W and 0 <= r0 < H and 0 <= r1 < H):
                    _die(f"defect txt 第 {ln} 行矩形越界 "
                         f"(col {c0}-{c1}, row {r0}-{r1})，帧 {(H, W)}")
                mask[r0:r1 + 1, c0:c1 + 1] = True
                n_rect += 1
            else:
                _die(f"defect txt 第 {ln} 行应为 2 列（col row）或 4 列"
                     f"（col0 col1 row0 row1），实得 {len(vals)} 列: {s!r}")
    print(f"[s1prep] defect txt 列表: {path}  点={n_pt} 矩形={n_rect} "
          f"bad={int(mask.sum())}/{H * W}", flush=True)
    return mask


def _apply_defect(a, bad_mask):
    """坏像素 = 3×3 邻域（越界侧不采样）内非坏像素的中值替代（[Task36]）。

    中值 float32 计算；邻域无任何好像素时回退为含坏像素的 3×3 邻域中值；
    写回整型 dtype 用 np.trunc 后 astype（与 --gain 同一截断纪律），float32 保持。
    bad_mask 无坏像素时原样返回（逐位不变）。
    """
    if not bad_mask.any():
        return a
    H, W = a.shape
    af = a.astype(np.float32)
    ys, xs = np.nonzero(bad_mask)
    n_good = np.empty((8, ys.size), dtype=np.float32)   # 好像素中值用（坏/越界 = nan）
    n_all = np.empty((8, ys.size), dtype=np.float32)    # 回退用（越界 = nan，坏像素保留原值）
    k = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            yy = ys + dy
            xx = xs + dx
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)     # 越界侧不采样
            yy = np.clip(yy, 0, H - 1)
            xx = np.clip(xx, 0, W - 1)
            v = af[yy, xx]
            inb = ok.astype(np.float32)                          # 1=在界
            n_all[k] = np.where(inb > 0, v, np.nan)
            n_good[k] = np.where(ok & ~bad_mask[yy, xx], v, np.nan)
            k += 1
    with np.errstate(all='ignore'), np.errstate(invalid='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')      # nanmedian 全 NaN 切片属预期回退路径
            med = np.nanmedian(n_good, axis=0)           # 好像素中值（坏/越界 = nan 不计）
            fallback = ~np.isfinite(med)
            if fallback.any():                           # 邻域无好像素 → 含坏像素邻域中值
                med[fallback] = np.nanmedian(n_all[:, fallback], axis=0)
        still = ~np.isfinite(med)                    # 理论不可达（8 邻域必非空）；保底
        if still.any():
            med[still] = af[ys[still], xs[still]]
    out = af.copy()
    out[ys, xs] = med
    if a.dtype == np.float32:
        return out
    return np.trunc(out).astype(a.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tif', help='输入 tif 或 mrc（mrc 按 --input-format/扩展名识别）')
    ap.add_argument('out_npy')
    ap.add_argument('--dtype', default='auto', choices=['auto', 'uint8', 'uint16', 'float32'])
    ap.add_argument('--input-format', default='auto', choices=['auto', 'tif', 'mrc'])
    ap.add_argument('--gain', default=None, help='gain tif/mrc（默认空 = 不应用）')
    ap.add_argument('--gain-rot', type=int, default=0, choices=[0, 90, 180, 270])
    ap.add_argument('--gain-flip', default='none', choices=['none', 'lr', 'ud'])
    ap.add_argument('--throw', type=int, default=0, help='丢最前 N 帧（默认 0）')
    ap.add_argument('--skip', type=int, default=0,
                    help='每 N 帧丢一帧（通用运动校正语义，在 throw 之后序列上执行；默认 0）')
    ap.add_argument('--defect', default=None,
                    help='[Task36] 坏像素掩膜 mrc（非零=坏像素）或 txt 坐标列表'
                         '（col row / col0 col1 row0 row1 含两端）；gain 之后、落盘前应用，'
                         '坏像素=3×3 邻域好像素中值替代；默认空 = 不应用（逐位不变）')
    args = ap.parse_args()

    t0 = time.time()
    ext = os.path.splitext(args.tif)[1].lower()
    fmt = args.input_format
    if fmt == 'auto':
        fmt = 'mrc' if ext in MRC_EXTS else 'tif'

    gain = None
    if fmt == 'tif':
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

            if args.gain is not None:
                gain = _load_gain(args.gain, H, W, args.gain_rot, args.gain_flip)
            defect_mask = None
            if args.defect is not None:
                defect_mask = _load_defect(args.defect, H, W)
            kept = _frame_indices(n, args.throw, args.skip)
            m = len(kept)

            arr = np.lib.format.open_memmap(args.out_npy, mode='w+', dtype=out_dtype, shape=(m, H, W))
            t_dec = 0.0
            for i in range(m):
                t = time.time()
                a = tf.pages[kept[i]].asarray()
                t_dec += time.time() - t
                if a.shape != (H, W):
                    a = a.reshape(H, W)
                if gain is not None:
                    a = _apply_gain(a, gain, out_dtype)
                if defect_mask is not None:
                    a = _apply_defect(a, defect_mask)   # [Task36] gain 之后、落盘之前
                arr[i] = a
                if i % 10 == 0 or i == m - 1:
                    print(f"  frame {i+1}/{m} ({time.time()-t0:.1f}s)", flush=True)
            arr.flush()
    else:
        mrc = _mrc_read.read_mrc(args.tif)
        if mrc.ndim != 3:
            _die(f"mrc 维度非 3（实得 {mrc.ndim}）: {args.tif}")
        nz, H, W = mrc.shape
        src_dtype = mrc.dtype
        if args.dtype == 'auto':
            out_dtype = src_dtype
        else:
            out_dtype = np.dtype(args.dtype)
        print(f"[s1prep] {os.path.basename(args.tif)} (mrc): {nz} frames {H}x{W} src_dtype={src_dtype} "
              f"-> out_dtype={out_dtype}", flush=True)

        if args.gain is not None:
            gain = _load_gain(args.gain, H, W, args.gain_rot, args.gain_flip)
        defect_mask = None
        if args.defect is not None:
            defect_mask = _load_defect(args.defect, H, W)
        kept = _frame_indices(nz, args.throw, args.skip)
        m = len(kept)

        arr = np.lib.format.open_memmap(args.out_npy, mode='w+', dtype=out_dtype, shape=(m, H, W))
        for i in range(m):
            a = mrc[kept[i]]
            if gain is not None:
                a = _apply_gain(np.asarray(a), gain, out_dtype)
            if defect_mask is not None:
                a = _apply_defect(np.asarray(a), defect_mask)   # [Task36] gain 之后、落盘之前
            arr[i] = a
            if i % 10 == 0 or i == m - 1:
                print(f"  frame {i+1}/{m} ({time.time()-t0:.1f}s)", flush=True)
        arr.flush()
        del mrc

    dt = time.time() - t0
    sz = os.path.getsize(args.out_npy) / 1e9
    print(f"[s1prep] DONE {args.out_npy} {sz:.2f} GB  frames={m}  total={dt:.1f}s", flush=True)


if __name__ == '__main__':
    main()
