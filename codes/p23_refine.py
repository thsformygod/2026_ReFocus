#!/usr/bin/env python3
""" Phase 3 fast: 全分辨率重建 —— 数学等价的提速实现

改动一览（全局索引）：
  [改动 1] mGCorrect3D_lowmem -> PatchField：权重场只依赖几何与位移、与帧无关
           ⇒ 在 stride=16 的粗网格上算（面积 1/256），再把**位移场**线性升采样
  [改动 2] 全局相位斜坡从「全分辨率 rfft2+shift+irfft2」搬到 FourierCrop 之后
           ⇒ RampCropped（依据恒等式 Gather(Shift(fr,g),p) == Shift(Gather(fr,p),g)）
  [改动 3] 帧源改用原位深 S1（uint8/uint16，与 TIFF 逐位相同）；FFT 直接 float32->complex64
  [改动 5] 整数重采样改「展平 1D + int32 偏移」：src[iy*W+ix] 代替 frame[iy, ix]
  [改动 7] (§6.1-1) gather 行块改为「先在粗网格上做 y 插值(小块)，再 x 插到全宽」
           —— 不再对 (yHc,W) 的 colx 做 512 行的 fancy-index 大复印
  [改动 8] (§6.1-2) 索引数学 np.round(xx-sxb, out=sxb) 拆成 subtract + rint（少一次全尺寸 temp）
  [改动 9] (§6.1-3) RampCropped 的 exp(i(U fX + V fY)) 拆成两个一维因子外积
  [改动 10](§6.1-4) 粗网格权重图 (nPatches,yHc,xWc) 帧无关 ⇒ 构造时算一次，
           per-frame 只做 tensordot 加权求和

★ 评分核 fast_score / parabola_scan_opt / 输出网格与体素均未改动。
★ 单进程：--multi-proc 必须为 1（代码内 assert）。

═══════════════════════════════════════════════════════════════════════
输出级选项 —— 在 fast 版基础上只改输出求和级两处：

  [M1] --gather-mode bilinear（默认）：PatchField.correct 的整数 round 最近邻
        重采样 → 分数坐标双线性插值（边缘 clamp，语义与原 clip 一致）。
        --gather-mode int = 原路径，仅供 Bcheck 逐位回归。
  [M2] --neg-clamp 0（默认）：负值不截 0（带符号输出，中性口径）。
        --neg-clamp 1 = 原路径，仅供 Bcheck 逐位回归。

[M3 已删除] --fm-dose/--dose-kv（剂量加权）路径已整体删除（是删除，非默认关闭）；
本项目全线禁用剂量加权/曝光模型。
═══════════════════════════════════════════════════════════════════════
"""
import sys, os, time, json, numpy as np

# [Task35] GPU 后端设备抽象层。cpu 默认路径不进入其 gpu 分支（零副作用 import）。
import p23_xp as _XPM

# ── 多线程 FFT 后端 ──
try:
    from scipy.fft import rfft2 as _sp_rfft2, irfft2 as _sp_irfft2
    _HAS_SCIPY_FFT = True
except ImportError:
    _HAS_SCIPY_FFT = False


def fft_rfft2(arr, workers=-1):
    if _HAS_SCIPY_FFT:
        return _sp_rfft2(arr, workers=workers)
    return np.fft.rfft2(arr)


def fft_irfft2(arr, s, workers=-1):
    if _HAS_SCIPY_FFT:
        return _sp_irfft2(arr, s=s, workers=workers)
    return np.fft.irfft2(arr, s=s)


# ═══════════════════════════════════════════════════════════════
# 变换链记录器
# ═══════════════════════════════════════════════════════════════
class TransformRecorder:
    def __init__(self): self.steps = []

    def record(self, name, input_shape, output_shape, pixel_size=None, note=None):
        step = {'step': name, 'input': list(input_shape), 'output': list(output_shape)}
        if pixel_size is not None:
            if isinstance(pixel_size, (list, tuple)):
                step['pixel_in'] = pixel_size[0]; step['pixel_out'] = pixel_size[1]
            else:
                step['pixel_size_A'] = pixel_size
        if note: step['note'] = note
        self.steps.append(step)

    def to_list(self): return self.steps


# ═══════════════════════════════════════════════════════════════
# 参考实现（保留，供 --check-field 逐位对照与审计）
# ═══════════════════════════════════════════════════════════════
class Phase3Shifter:
    """参考实现：预计算 bin0 分辨率频率网格 + 全分辨率相位斜坡。"""
    __slots__ = ['U', 'V', 'W', 'H']

    def __init__(self, H, W):
        self.W = W; self.H = H
        cmpX = W // 2 + 1; cmpY = H
        u = np.arange(cmpX, dtype=np.float32); v = np.arange(cmpY, dtype=np.float32)
        vf = np.where(v > cmpY // 2, v - cmpY, v).astype(np.float32)
        self.U, self.V = np.meshgrid(u, vf, indexing='ij')  # [cmpX, cmpY]

    def shift(self, ff, sx, sy):
        # [Task35·dtype 纪律] fX float64 计算（1.26 标量-标量语义）；U×fX 显式钉
        # float32（= 1.26 value-based 隐式行为的显式化，2.x NEP50 下不再漂移）
        fX = np.float64(sx) * (2.0 * np.pi / self.W); fY = np.float64(sy) * (2.0 * np.pi / self.H)
        phase = (self.U * np.float32(fX) + self.V * np.float32(fY)).astype(np.float32)
        e_phase = np.cos(phase).T + 1j * np.sin(phase).T
        return (ff * e_phase).astype(np.complex64)


def mGCorrect3D_lowmem(frame_real, shifts_raw, centers_raw, bad_mask, W, H):
    """参考实现：每帧在 (H,W) float64 上给 25 个 patch 重算权重场。"""
    nPatches = shifts_raw.shape[0]
    xx = np.arange(W, dtype=np.float32); yy = np.arange(H, dtype=np.float32)[:, None]
    sx_acc = np.zeros((H, W), dtype=np.float64)
    sy_acc = np.zeros((H, W), dtype=np.float64)
    w_acc = np.zeros((H, W), dtype=np.float64)
    for pi in range(nPatches):
        if bad_mask[pi]:
            continue
        cx, cy = centers_raw[pi]
        dx = (xx - cx) / W
        dy = (yy - cy) / H
        d2 = dx * dx + dy * dy
        mask = d2 < 0.36
        w = np.where(mask, np.exp(-100.0 * np.sqrt(d2, where=mask)), 0.0)
        sx_acc += w * shifts_raw[pi, 0]
        sy_acc += w * shifts_raw[pi, 1]
        w_acc += w
    shx = np.divide(sx_acc, w_acc, out=np.zeros_like(sx_acc), where=w_acc > 0)
    shy = np.divide(sy_acc, w_acc, out=np.zeros_like(sy_acc), where=w_acc > 0)
    src_x = np.clip(np.round(xx[None, :] - shx).astype(np.int32), 0, W - 1)
    src_y = np.clip(np.round(yy + 0 - shy).astype(np.int32), 0, H - 1)
    return frame_real[src_y, src_x]


def fourier_crop(fft, in_cmpX, in_cmpY, out_cmpX, out_cmpY):
    r = np.zeros((out_cmpY, out_cmpX), dtype=np.complex64)
    cH = min(out_cmpY // 2, in_cmpY // 2); cX = min(out_cmpX, in_cmpX)
    r[:cH, :cX] = fft[:cH, :cX]
    if out_cmpY - cH > 0 and in_cmpY - cH > 0:
        r[out_cmpY - cH:, :cX] = fft[in_cmpY - cH:, :cX]
    return r


# ═══════════════════════════════════════════════════════════════
# [改动 2+9] RampCropped —— 相位斜坡搬到 FourierCrop 之后
# ═══════════════════════════════════════════════════════════════
class RampCropped:
    """把 Phase3Shifter.shift 的全分辨率相位斜坡搬到 FourierCrop 之后。

    依据：Gather(Shift(fr,g),p) == Shift(Gather(fr,p),g)
    —— 整数索引重映射与频域乘 exp(-i 2π(u gx/W + v gy/H)) 都是位移不变算子。

    频率取值必须与 fourier_crop 的取点**逐点对齐**：
      · 保留行 = arange(0,cH) ∪ arange(in_cmpY-cH, in_cmpY)，cH = min(out_cmpY//2, in_cmpY//2)
      · 行的真实频率 = r (r <= in_cmpY//2) 或 r - in_cmpY (r > in_cmpY//2)
        —— 与 Phase3Shifter 参考实现的 vf 判据 (>) 一致
      · 列 rfft 全为非负频，取 u = 0..out_cmpX-1
    """
    __slots__ = ['W', 'H', 'U', 'V']

    def __init__(self, in_cmpY, in_cmpX, out_cmpX, out_cmpY):
        self.W = in_cmpX * 2 - 2          # = 原图宽
        self.H = in_cmpY
        cH = min(out_cmpY // 2, in_cmpY // 2)
        rows = np.concatenate([np.arange(0, cH), np.arange(in_cmpY - cH, in_cmpY)]).astype(np.float32)
        rows[rows > in_cmpY // 2] -= in_cmpY
        assert rows.size == out_cmpY, f"ramp rows {rows.size} != out_cmpY {out_cmpY}"
        self.V = rows[:, None].copy()                                    # (out_cmpY,1) float32
        self.U = np.arange(out_cmpX, dtype=np.float32)[None, :].copy()    # (1,out_cmpX) float32

    def apply(self, cropped, sx, sy):
        """与 Phase3Shifter.shift(ff, sx, sy) 在同一些频点上等价。"""
        # [Task35·dtype 纪律] fX float64 计算（1.26 标量-标量语义）；U×fX 显式钉
        # float32（= 1.26 value-based 隐式行为的显式化，两 numpy 版本逐位一致；
        # 与 p23_xp.RampCroppedGPU.apply 同式镜像）
        fX = np.float64(sx) * (2.0 * np.pi / self.W); fY = np.float64(sy) * (2.0 * np.pi / self.H)
        # [改动 9] exp(i(U fX + V fY)) = exp(i U fX) · exp(i V fY)（外积）
        eu = np.exp(1j * (self.U * np.float32(fX))).astype(np.complex64).ravel()      # (out_cmpX,)
        ev = np.exp(1j * (self.V * np.float32(fY))).astype(np.complex64).ravel()      # (out_cmpY,)
        e = np.multiply.outer(ev, eu)                                     # (out_cmpY,out_cmpX)
        np.multiply(cropped, e, out=e)
        return e


# ═══════════════════════════════════════════════════════════════
# [改动 1+7+8+10] PatchField —— 粗网格权重场 + 位移场线性升采样 + 分块 1D gather
# ═══════════════════════════════════════════════════════════════
class PatchField:
    """mGCorrect3D_lowmem 参考实现的等价提速版。

    参考实现每帧在 (H,W) float64 上做：
        d2 = ((x-cx)/W)^2 + ((y-cy)/H)^2 ; m = d2<0.36 ; w = m*exp(-100*sqrt(d2))
        shx = Σ w·s / Σ w   (同理 shy)
        src = round(x - shx), round(y - shy) -> 整数重采样
    权重 w 只依赖 (cx,cy) 与坐标 ⇒ **与帧无关**；位移只进 Σw·s 的加权求和。
    ⇒ 在 stride 粗网格上算（面积 1/stride²），再把位移场线性升采样回全分辨率。
    stride=1 时粗网格节点 = 参考实现的整数像素位置，插值退化为恒等 ⇒ 与参考实现逐位一致（见 _selftest.py）。
    """
    __slots__ = ['W', 'H', 'stride', 'fdtype', 'xWc', 'yHc', 'Wmaps', 'Wsum',
                 'i0', 'fx', 'j0', 'fy', 'xx', 'yy']

    def __init__(self, W, H, centers_raw, bad_mask, stride=16, fdtype=np.float64):
        self.W = W; self.H = H; self.stride = int(stride)
        self.fdtype = np.dtype(fdtype)
        s = self.stride
        xWc = int(np.ceil(W / s)) + 2; yHc = int(np.ceil(H / s)) + 2
        self.xWc = xWc; self.yHc = yHc
        # 粗网格节点坐标 = 每个 stride 格的中心
        gx_c = (np.arange(xWc, dtype=np.float64) * s + (s - 1) * 0.5) / float(W)
        gy_c = (np.arange(yHc, dtype=np.float64) * s + (s - 1) * 0.5) / float(H)
        nP = centers_raw.shape[0]
        # [改动 10] 权重图帧无关 ⇒ 构造时算一次
        Wmaps = np.zeros((nP, yHc, xWc), dtype=np.float64)
        for pi in range(nP):
            if bad_mask[pi]:
                continue
            cx = float(centers_raw[pi, 0]) / float(W)
            cy = float(centers_raw[pi, 1]) / float(H)
            dx = gx_c - cx
            dy = gy_c - cy
            d2 = dx[None, :] ** 2 + dy[:, None] ** 2
            m = d2 < 0.36
            Wmaps[pi] = np.where(m, np.exp(-100.0 * np.sqrt(d2, out=np.ones_like(d2), where=m)), 0.0)
        self.Wmaps = Wmaps
        self.Wsum = Wmaps.sum(axis=0)
        # 全分辨率 -> 粗网格 的线性插值索引/权重（与棒 2 同名公式）
        gx = (np.arange(W, dtype=np.float64) - (s - 1) * 0.5) / s
        self.i0 = np.clip(np.floor(gx).astype(np.int32), 0, xWc - 2)
        self.fx = np.clip(gx - self.i0, 0.0, 1.0).astype(self.fdtype)
        gy = (np.arange(H, dtype=np.float64) - (s - 1) * 0.5) / s
        self.j0 = np.clip(np.floor(gy).astype(np.int32), 0, yHc - 2)
        self.fy = np.clip(gy - self.j0, 0.0, 1.0).astype(self.fdtype)
        self.xx = np.arange(W, dtype=np.float32)
        self.yy = np.arange(H, dtype=np.float32)

    # ── 位移场（粗网格 → 全分辨率）──
    def field(self, shifts_raw):
        sxg = np.tensordot(shifts_raw[:, 0], self.Wmaps, axes=(0, 0))
        syg = np.tensordot(shifts_raw[:, 1], self.Wmaps, axes=(0, 0))
        a = np.divide(sxg, self.Wsum, out=np.zeros_like(sxg), where=self.Wsum > 0)
        b = np.divide(syg, self.Wsum, out=np.zeros_like(syg), where=self.Wsum > 0)
        if self.fdtype != np.float64:
            a = a.astype(self.fdtype); b = b.astype(self.fdtype)
        return a, b

    def field_full(self, shifts_raw):
        """升采样后的全分辨率位移场 (shx, shy)，只用于 --check-field 诊断。"""
        a, b = self.field(shifts_raw)
        jb = self.j0; fyb = self.fy
        cb_x = a[jb] * (1.0 - fyb)[:, None] + a[jb + 1] * fyb[:, None]      # (H, xWc)
        cb_y = b[jb] * (1.0 - fyb)[:, None] + b[jb + 1] * fyb[:, None]
        shx = cb_x[:, self.i0] * (1.0 - self.fx)[None, :] + cb_x[:, self.i0 + 1] * self.fx[None, :]
        shy = cb_y[:, self.i0] * (1.0 - self.fx)[None, :] + cb_y[:, self.i0 + 1] * self.fx[None, :]
        return shx, shy

    # ── 主路径：重采样（int = 参考实现整数 round；bilinear = 分数坐标双线性）──
    def correct(self, frame, shifts_raw, block=512, check=False, interp='bilinear'):
        H, W = self.H, self.W
        a, b = self.field(shifts_raw)
        out = np.empty((H, W), dtype=np.float32)
        src = np.asarray(frame).reshape(-1)
        xx = self.xx
        if interp == 'bilinear':
            src_f32 = np.asarray(frame, dtype=np.float32).reshape(-1)   # [M1] 平坦 float32 源
        for y0 in range(0, H, block):
            y1 = min(H, y0 + block)
            jb = self.j0[y0:y1]
            fyb = self.fy[y0:y1]
            # [改动 7] 先在粗网格上做 y 插值（小块 (nb, xWc)），再 x 插到全宽
            cb_x = a[jb] * (1.0 - fyb)[:, None] + a[jb + 1] * fyb[:, None]
            cb_y = b[jb] * (1.0 - fyb)[:, None] + b[jb + 1] * fyb[:, None]
            sxb = cb_x[:, self.i0] * (1.0 - self.fx)[None, :] + cb_x[:, self.i0 + 1] * self.fx[None, :]
            syb = cb_y[:, self.i0] * (1.0 - self.fx)[None, :] + cb_y[:, self.i0 + 1] * self.fx[None, :]
            # [改动 8] subtract（不再造 xx[None,:]-sxb 这个全尺寸中间量）
            np.subtract(xx[None, :], sxb, out=sxb)
            np.subtract(self.yy[y0:y1, None], syb, out=syb)
            if interp == 'bilinear':
                # [M1] 分数坐标双线性：采样点 (sxb, syb)，边缘 clamp（与原 clip 语义一致）。
                #     源行/列可能越出当前行块 ⇒ 用全图平坦 1D 偏移 gather（同 [改动 5] 风格）。
                np.clip(sxb, 0.0, W - 1.0, out=sxb)
                np.clip(syb, 0.0, H - 1.0, out=syb)
                ix0 = sxb.astype(np.int32)
                np.minimum(ix0, W - 2, out=ix0)          # sxb<=W-1 ⇒ 越界安全
                iy0 = syb.astype(np.int32)
                np.minimum(iy0, H - 2, out=iy0)
                fx = (sxb - ix0).astype(np.float32)
                fy = (syb - iy0).astype(np.float32)
                w00 = ((1.0 - fx) * (1.0 - fy)).astype(np.float32)
                w10 = (fx * (1.0 - fy)).astype(np.float32)
                w01 = ((1.0 - fx) * fy).astype(np.float32)
                w11 = (fx * fy).astype(np.float32)
                np.multiply(iy0, np.int32(W), out=iy0)     # iy0 = 行基偏移（此后不再原地改）
                off00 = iy0 + ix0
                off10 = iy0 + (ix0 + 1)
                off01 = (iy0 + np.int32(W)) + ix0
                off11 = (iy0 + np.int32(W)) + (ix0 + 1)
                del ix0, iy0, fx, fy
                out[y0:y1] = src_f32[off00] * w00
                out[y0:y1] += src_f32[off10] * w10
                out[y0:y1] += src_f32[off01] * w01
                out[y0:y1] += src_f32[off11] * w11
                del off00, off10, off01, off11, w00, w10, w01, w11
            else:
                # 原 [改动 8] 整数路径：rint + clip
                np.rint(sxb, out=sxb)
                np.clip(sxb, 0.0, W - 1, out=sxb)
                np.rint(syb, out=syb)
                np.clip(syb, 0.0, H - 1, out=syb)
                ix = sxb.astype(np.int32)
                iy = syb.astype(np.int32)
                if check:
                    ix2, iy2 = ix.copy(), iy.copy()
                # [改动 5] 展平 1D + int32 偏移
                np.multiply(iy, np.int32(W), out=iy)
                np.add(iy, ix, out=iy)
                out[y0:y1] = src[iy]
                if check:
                    ref = np.asarray(frame)[iy2, ix2]
                    assert np.array_equal(out[y0:y1], ref), f"[check-gather] mismatch at rows {y0}:{y1}"
        return out


def write_mrc(data, path, pixel_size=1.0):
    """MRC 2000 header —— 与 Phase 3 参考实现的 write_mrc 逐字节同构。"""
    import struct
    ny, nx = data.shape
    nz = 1; mode = 2
    cell_a = pixel_size * nx; cell_b = pixel_size * ny; cell_c = pixel_size
    dmin, dmax, dmean = float(data.min()), float(data.max()), float(data.mean())
    hdr = bytearray(1024)
    struct.pack_into('<i', hdr, 0, nx)
    struct.pack_into('<i', hdr, 4, ny)
    struct.pack_into('<i', hdr, 8, nz)
    struct.pack_into('<i', hdr, 12, mode)
    struct.pack_into('<i', hdr, 16, 0)
    struct.pack_into('<i', hdr, 20, 0)
    struct.pack_into('<i', hdr, 24, 0)
    struct.pack_into('<i', hdr, 28, nx)
    struct.pack_into('<i', hdr, 32, ny)
    struct.pack_into('<i', hdr, 36, nz)
    struct.pack_into('<f', hdr, 40, cell_a)
    struct.pack_into('<f', hdr, 44, cell_b)
    struct.pack_into('<f', hdr, 48, cell_c)
    struct.pack_into('<f', hdr, 52, 90.0)
    struct.pack_into('<f', hdr, 56, 90.0)
    struct.pack_into('<f', hdr, 60, 90.0)
    struct.pack_into('<i', hdr, 64, 1)
    struct.pack_into('<i', hdr, 68, 2)
    struct.pack_into('<i', hdr, 72, 3)
    struct.pack_into('<f', hdr, 76, dmin)
    struct.pack_into('<f', hdr, 80, dmax)
    struct.pack_into('<f', hdr, 84, dmean)
    struct.pack_into('<i', hdr, 88, 0)
    struct.pack_into('<i', hdr, 92, 0)
    struct.pack_into('<f', hdr, 96, pixel_size)
    struct.pack_into('<f', hdr, 100, pixel_size)
    struct.pack_into('<f', hdr, 104, pixel_size)
    with open(path, 'wb') as f:
        f.write(hdr); f.write(data.astype(np.float32).tobytes())


def _write_mrc3(data, path, pixel_size=1.0):
    """[Task36] 3D 栈 MRC —— 头字段与 write_mrc 同构（nz=切片数；mode=2 float32；
    cella/像素尺寸与主输出一致；dmin/dmax/dmean 覆盖全部切片）。"""
    import struct
    nz, ny, nx = data.shape
    mode = 2
    cell_a = pixel_size * nx; cell_b = pixel_size * ny; cell_c = pixel_size
    dmin, dmax, dmean = float(data.min()), float(data.max()), float(data.mean())
    hdr = bytearray(1024)
    struct.pack_into('<i', hdr, 0, nx)
    struct.pack_into('<i', hdr, 4, ny)
    struct.pack_into('<i', hdr, 8, nz)
    struct.pack_into('<i', hdr, 12, mode)
    struct.pack_into('<i', hdr, 28, nx)
    struct.pack_into('<i', hdr, 32, ny)
    struct.pack_into('<i', hdr, 36, nz)
    struct.pack_into('<f', hdr, 40, cell_a)
    struct.pack_into('<f', hdr, 44, cell_b)
    struct.pack_into('<f', hdr, 48, cell_c)
    struct.pack_into('<f', hdr, 52, 90.0)
    struct.pack_into('<f', hdr, 56, 90.0)
    struct.pack_into('<f', hdr, 60, 90.0)
    struct.pack_into('<i', hdr, 64, 1)
    struct.pack_into('<i', hdr, 68, 2)
    struct.pack_into('<i', hdr, 72, 3)
    struct.pack_into('<f', hdr, 76, dmin)
    struct.pack_into('<f', hdr, 80, dmax)
    struct.pack_into('<f', hdr, 84, dmean)
    struct.pack_into('<f', hdr, 96, pixel_size)
    struct.pack_into('<f', hdr, 100, pixel_size)
    struct.pack_into('<f', hdr, 104, pixel_size)
    with open(path, 'wb') as f:
        f.write(hdr); f.write(data.astype(np.float32).tobytes())


# ═══════════════════════════════════════════════════════════════
# [Task36] --out-stack N：对齐帧栈输出（每 N 帧求和为一个 mrc；N=0 关 = 逐位不变）
#   语义（写明）：栈片 = N 个「对齐后帧」在输出网格（bin 后 outH×outW）上的求和；
#   单帧对齐帧 = 该帧 gather→rfft2→FourierCrop→相位斜坡后的频谱经 irfft2 的实部
#   （与主输出同一条频域链）。求和在频域按帧序累加（与主输出 sum_freq 同序），
#   irfft2 线性 ⇒ 栈片 = irfft2(ΣN 帧 cropped / norm)，数学与逐帧求和一致。
#   切片收尾与主输出同构：[:, :outW] -> flip（[M2] neg_clamp=1 时同样截 0）。
#   自洽性质：--out-stack N=nF 时栈片 0 与主输出 aligned.mrc 逐位一致（_m1_matrix 验证）。
#   GPU 路径：累加与 irfft2 驻卡（_XPM.fft_irfft2_batch，已镜像自测覆盖），收尾回 host。
# ═══════════════════════════════════════════════════════════════
def _stack_finish(img_real, out_cmpX, outW, neg_clamp):
    """栈片收尾（host）：[:, :outW] -> flip -> 可选 neg_clamp（与主输出同构）。"""
    img = img_real[:, :outW][::-1]
    if neg_clamp:
        img[img < 0] = 0
    return img


def _stack_flush(stack_freq, stack_arr, si, norm_factor, out_cmpY, out_cmpX, outW,
                 neg_clamp, device, fft_workers=-1):
    """栈片落定：acc/norm -> irfft2 -> 收尾，写入 stack_arr[si]（cpu/gpu 双路径）。"""
    if device == 'gpu':
        inv = _XPM.fft_irfft2_batch(stack_freq / norm_factor,
                                    s=(out_cmpY, (out_cmpX - 1) * 2))
        img = _XPM.asnumpy(inv.real.astype(np.float32))
    else:
        img = fft_irfft2(stack_freq / norm_factor, s=(out_cmpY, (out_cmpX - 1) * 2),
                         workers=fft_workers).real.astype(np.float32)
    stack_arr[si] = _stack_finish(img, out_cmpX, outW, neg_clamp)


def xcf_dims(W, H):
    fB = min(W / 2048., H / 2048.)
    if fB < 1: fB = 1.0
    xW = int(W / fB + 0.5); xH = int(H / fB + 0.5)
    cxH = (xH // 2) * 2; cxX = xW // 2 + 1
    xbX = (W // 2 + 1 - 1.0) / (cxX - 1.0) if cxX > 1 else 1.0
    xbY = float(H) / float(cxH); xb = max(xbX, xbY)
    return cxH, xW, cxX, xb


# ═══════════════════════════════════════════════════════════════
# [Task34] --workers > 1：phase3 帧级多进程（spawn）
#
# 设计（等价性依据）：
#   · 帧间无依赖 —— 每帧的 correct->fft->crop->ramp 只依赖该帧数据与其位移，
#     sum_freq 的累加才是共享状态。并行任务 = 单帧全链，返回裁剪后频谱。
#   · 主进程按帧序（imap 有序）逐帧 `sum_freq += cropped`，加法顺序与串行
#     基线完全一致 ⇒ 输出与 --workers 1 **逐位一致**（md5 相同，见 _b5_matrix）。
#   · 子进程经 spawn 启动，S1 以 mmap_mode='r' 只读打开（OS 页缓存共享，
#     不复制）；PatchField/RampCropped 每子进程重建一次（权重场帧无关，构造廉价）。
#   · 子进程 FFT workers = max(1, --fft-workers // workers)，抑制超订；
#     scipy pocketfft 的 workers 数只切分变换批、不改单个变换的浮点序列
#     ⇒ 不影响逐位结果（_b5_matrix 冒烟实测核验）。
# ═══════════════════════════════════════════════════════════════
_P3_CTX = {}


def _p3_worker_init(cfg):
    """spawn 子进程初始化：重开 S1 mmap（只读）+ 重建 PatchField/RampCropped。"""
    frames = np.load(cfg['s1_path'], mmap_mode='r')
    pf = PatchField(cfg['W'], cfg['H'], cfg['centers_raw'],
                    np.zeros(cfg['n_patches'], dtype=bool),
                    stride=cfg['stride'], fdtype=cfg['fdtype'])
    ramp = RampCropped(cfg['in_cmpY'], cfg['in_cmpX'], cfg['out_cmpX'], cfg['out_cmpY'])
    _P3_CTX.clear()
    _P3_CTX.update(frames=frames, pf=pf, ramp=ramp, cfg=cfg)


def _p3_frame_task(frame_idx):
    """单帧全链：gather -> rfft2 -> fourier_crop -> 相位斜坡。返回 (idx, 频谱, 分步计时)。"""
    c = _P3_CTX
    cfg = c['cfg']
    t1 = time.time()
    corrected = c['pf'].correct(c['frames'][frame_idx], cfg['sp_p_raw'][frame_idx],
                                block=cfg['block'], interp=cfg['gather_mode'])
    t_patch = time.time() - t1
    t2 = time.time()
    cfft = fft_rfft2(corrected, workers=cfg['fft_w']).astype(np.complex64)
    t_fft = time.time() - t2
    t3 = time.time()
    cropped = fourier_crop(cfft, cfg['in_cmpX'], cfg['in_cmpY'], cfg['out_cmpX'], cfg['out_cmpY'])
    cropped = c['ramp'].apply(cropped, -cfg['sp_g_raw'][frame_idx, 0], -cfg['sp_g_raw'][frame_idx, 1])
    t_cr = time.time() - t3
    return frame_idx, cropped, (t_patch, t_fft, t_cr)


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('uid')
    p.add_argument('s1_npy')
    p.add_argument('sp_global_npy')
    p.add_argument('sp_patch_npy')
    p.add_argument('patch_centers_xcf_npy')
    p.add_argument('output_dir')
    p.add_argument('--output-bin', type=int, default=4)
    p.add_argument('--pixel-size', type=float, default=0.26)
    p.add_argument('--xb', type=float, default=None)
    p.add_argument('--fft-workers', type=int, default=-1)
    p.add_argument('--multi-proc', type=int, default=1)
    p.add_argument('--workers', type=int, default=1,
                   help='[Task34] >1 = phase3 帧级多进程（spawn；主进程按帧序累加，'
                        '输出与单进程逐位一致）。默认 1 = 原串行路径（逐位基线）')
    p.add_argument('--stride', type=int, default=16, help='PatchField 粗网格步长 (1=退回全分辨率位移场)')
    p.add_argument('--block', type=int, default=512, help='gather 行块高度')
    p.add_argument('--field-dtype', type=str, default='float32', choices=['float64', 'float32'],
                   help='位移场/索引数学的 dtype（棒 2 口径 = float32，见棒03_diff §0）')
    p.add_argument('--check-field', type=int, default=0, help='1=与全分辨率参考场逐点对照并打印误差')
    p.add_argument('--no-intermediates', action='store_true')
    # ── [M1/M2] 输出级选项 ──
    p.add_argument('--gather-mode', choices=['int', 'bilinear'], default='bilinear',
                   help='[M1] int=原版整数 round（仅供 Bcheck 回归）；bilinear=分数坐标双线性（默认）')
    p.add_argument('--neg-clamp', type=int, choices=[0, 1], default=0,
                   help='[M2] 1=负值截 0（原版，仅供 Bcheck 回归）；0=保留负值（默认，带符号口径）')
    # ── [Task35] GPU 后端开关（默认 cpu = Task34 路径逐位不变）──
    p.add_argument('--device', default='cpu', choices=['cpu', 'gpu'],
                   help='[Task35] 执行设备：gpu = CuPy 后端（逐帧 gather→rfft2→FourierCrop→'
                        'ramp 上卡，sum_freq 按帧序累加；--workers = 帧上卡批大小）；'
                        'cpu = 默认路径（逐位基线）')
    # ── [Task36] OutStack（对标 mc3 -OutStack 1 binZ；默认 0 = 关 = 逐位不变）──
    p.add_argument('--out-stack', type=int, default=0,
                   help='[Task36] 对齐帧栈输出：每 N 帧求和为 <uid>_stack.mrc 的一个切片'
                        '（输出网格/dtype/头与主输出一致；neg_clamp=1 时切片同样截 0）。'
                        '0 = 关（默认，逐位不变）')
    args = p.parse_args()

    assert args.multi_proc == 1, '本版本单进程；禁止 --multi-proc >1（R2 硬约束）'

    uid = args.uid; out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time(); tr = TransformRecorder()

    print(f"[Phase3-fast] {uid}", flush=True)
    print(f" pixel_size={args.pixel_size}A, output_bin={args.output_bin}, stride={args.stride}, block={args.block}", flush=True)

    # ═══ 加载输入 ═══
    frames = np.load(args.s1_npy, mmap_mode='r'); nF, H, W = frames.shape
    sp_g = np.load(args.sp_global_npy); sp_p = np.load(args.sp_patch_npy); pc_xcf = np.load(args.patch_centers_xcf_npy)
    nPatches = sp_p.shape[1]
    print(f" [Input] Frames {nF}x{H}x{W} dtype={frames.dtype}  sp_g{sp_g.shape} sp_p{sp_p.shape}", flush=True)

    sp_g_range_x = [float(sp_g[:, 0].min()), float(sp_g[:, 0].max())]
    sp_g_range_y = [float(sp_g[:, 1].min()), float(sp_g[:, 1].max())]

    phase2_info = {}
    p2_info_path = os.path.join(out_dir, f'{uid}_xcf_info.json')
    if not os.path.exists(p2_info_path):
        p2_info_path = os.path.join(os.path.dirname(out_dir), '..', 'phase2_output', uid, f'{uid}_xcf_info.json')
    if os.path.exists(p2_info_path):
        with open(p2_info_path) as f: phase2_info = json.load(f)
        print(f" Loaded Phase 2 metadata: {p2_info_path}", flush=True)

    if args.xb is not None: xb = float(args.xb); xb_source = 'cli'
    elif phase2_info.get('xb'): xb = float(phase2_info['xb']); xb_source = 'phase2'
    else: _, _, _, xb = xcf_dims(W, H); xb_source = 'auto'
    print(f" xb: {xb:.4f} ({xb_source})", flush=True)

    raw_px = float(args.pixel_size)
    xcf_px = raw_px * xb; out_px = raw_px * args.output_bin
    cxH, xW, cxX_ref, xb_check = xcf_dims(W, H)
    in_cmpX = W // 2 + 1; in_cmpY = H
    outW = W // args.output_bin; outH = H // args.output_bin
    out_cmpX = outW // 2 + 1; out_cmpY = outH
    norm_factor = float(H * W) / float(outH * outW)

    assert sp_g.shape == (nF, 2)
    assert outH > 0 and outW > 0
    assert args.output_bin in [1, 2, 4]

    print(f" Pixel flow: bin0={raw_px:.3f}A -> XCF={xcf_px:.3f}A -> out(bin{args.output_bin})={out_px:.3f}A", flush=True)

    sp_g_raw = sp_g * xb; sp_p_raw = sp_p * xb; centers_raw = pc_xcf * xb
    sp_g_raw_rms = float(np.sqrt(np.mean(sp_g_raw ** 2)))
    print(f" sp_global RAW: RMS={sp_g_raw_rms:.2f}px", flush=True)
    print(f" FFT: {H}x{in_cmpX}(cmp) -> FourierCrop(bin{args.output_bin}): {outH}x{out_cmpX}(cmp)  norm={norm_factor:.1f}", flush=True)

    bad_mask = np.zeros(nPatches, dtype=bool)

    # ═══ 预计算 PatchField / RampCropped ═══
    tp = time.time()
    pf = PatchField(W, H, centers_raw, bad_mask, stride=args.stride,
                    fdtype=(np.float64 if args.field_dtype == 'float64' else np.float32))
    ramp = RampCropped(in_cmpY, in_cmpX, out_cmpX, out_cmpY)
    print(f" PatchField ready: (yHc,xWc)=({pf.yHc},{pf.xWc}) stride={pf.stride} fdtype={pf.fdtype.name} "
          f"Wmap={pf.Wmaps.nbytes/1e6:.1f}MB  {time.time()-tp:.1f}s", flush=True)

    if args.check_field:
        _check_field_against_template(pf, sp_p_raw[0], centers_raw, bad_mask, W, H)

    # ═══ 主循环（分支优先级 [Task35·棒2 返工]：device=gpu → workers>1(CPU spawn)
    #     → 串行。gpu 分支逐帧 gather→FFT→crop→ramp 上卡，sum_freq 按帧序累加；
    #     cpu 路径两分支行为与 Task34 逐位不变）═══
    if args.device == 'gpu':
        _XPM.set_device('gpu')
    xp_gpu = _XPM.get_xp() if args.device == 'gpu' else None
    sum_freq = ((xp_gpu.zeros((out_cmpY, out_cmpX), dtype=np.complex64)
                 if args.device == 'gpu' else
                 np.zeros((out_cmpY, out_cmpX), dtype=np.complex64)))
    # ═══ [Task36] --out-stack N（N=0 关 = 逐位不变；语义见 _stack_flush 上方注释）═══
    if args.out_stack < 0:
        raise SystemExit('[p23_refine] --out-stack 必须 >= 0')
    stack_n = int(args.out_stack)
    stack_arr = None
    if stack_n > 0:
        n_slices = (nF + stack_n - 1) // stack_n
        stack_arr = np.empty((n_slices, outH, outW), np.float32)
        stack_freq = ((xp_gpu.zeros((out_cmpY, out_cmpX), dtype=np.complex64)
                       if args.device == 'gpu' else
                       np.zeros((out_cmpY, out_cmpX), dtype=np.complex64)))
        stack_cnt = 0; stack_si = 0
        print(f" [Task36] out-stack: N={stack_n} -> {n_slices} slices "
              f"({outH}x{outW} float32)", flush=True)
    step_t = {'patch': [], 'fft': [], 'crop_ramp': []}
    frame_timing = []

    # [Task35·棒2 返工] device=gpu 分支必须最优先：--workers 在 gpu 语义 =
    # GPU 帧批大小（on-card batching），禁止进入 CPU spawn 多进程池
    #（集群实测：8 个 spawn 子进程在同卡各建 CUDA 上下文互相拖死；且 spawn 子进程
    # 返回 numpy cropped 会与驻留显存的 sum_freq 设备不匹配 → TypeError）。
    # gpu 分支内数据链全程驻留 xp：frames_d/corrected/cfft/cropped 均 cupy 数组，
    # sum_freq(cupy) += cropped(cupy) 设备一致；仅小量经 asnumpy 回 host。
    if args.device == 'gpu':
        # [Task35] GPU 主循环：预计算件上卡一次；逐帧 gather→rfft2→crop→ramp
        # 在卡上流水（帧临时即用即弃，cupy 内存池复用）；sum_freq 按帧序累加
        # （与 CPU 版相同的加法顺序，数学不变）。--workers = 帧上卡批大小：
        # 每批先把帧数据 H2D 预传，与上一批的计算重叠；默认 1 = 逐帧上卡。
        pfG = _XPM.PatchFieldGPU(pf)
        rampG = _XPM.RampCroppedGPU(ramp)
        nb = max(1, args.workers)
        print(f" [Task35] phase3 gpu: batch={nb} stride={args.stride} "
              f"gather={args.gather_mode}", flush=True)
        for b0 in range(0, nF, nb):
            b1 = min(nF, b0 + nb)
            frames_d = [xp_gpu.asarray(np.asarray(frames[i]))
                        for i in range(b0, b1)]
            for j, frame_idx in enumerate(range(b0, b1)):
                tf0 = time.time()
                t1 = time.time()
                corrected = pfG.correct(frames_d[j], sp_p_raw[frame_idx],
                                        interp=args.gather_mode)
                step_t['patch'].append(time.time() - t1)

                t2 = time.time()
                cfft = _XPM.fft_rfft2_batch(corrected).astype(np.complex64)
                step_t['fft'].append(time.time() - t2)

                t3 = time.time()
                cropped = _XPM.fourier_crop_dev(cfft, in_cmpX, in_cmpY, out_cmpX, out_cmpY)
                cropped = rampG.apply(cropped, -sp_g_raw[frame_idx, 0], -sp_g_raw[frame_idx, 1])
                sum_freq += cropped
                if stack_n > 0:   # [Task36] 频域按帧序累加（与 sum_freq 同序），驻卡
                    stack_freq += cropped
                    stack_cnt += 1
                    if stack_cnt == stack_n or frame_idx == nF - 1:
                        _stack_flush(stack_freq, stack_arr, stack_si, norm_factor,
                                     out_cmpY, out_cmpX, outW, args.neg_clamp,
                                     args.device)
                        stack_si += 1; stack_cnt = 0; stack_freq.fill(0)
                step_t['crop_ramp'].append(time.time() - t3)

                elapsed = time.time() - tf0; frame_timing.append(elapsed)
                if frame_idx % 10 == 0 or frame_idx == nF - 1:
                    print(f" Frame {frame_idx+1:3d}/{nF}: {elapsed:.2f}s, ~{elapsed*(nF-1-frame_idx):.0f}s remaining", flush=True)
            _XPM.free_mempool()
    elif args.workers > 1:   # [Task35·棒2 返工] 仅 --device cpu 可达（gpu 已被上方分支拦截）；Task34 CPU 帧级多进程路径，行为逐位不变
        import multiprocessing as _mp
        pool_cfg = dict(s1_path=args.s1_npy, W=W, H=H,
                        centers_raw=centers_raw, n_patches=nPatches,
                        stride=args.stride,
                        fdtype=(np.float64 if args.field_dtype == 'float64' else np.float32),
                        sp_p_raw=sp_p_raw, sp_g_raw=sp_g_raw,
                        gather_mode=args.gather_mode, block=args.block,
                        in_cmpX=in_cmpX, in_cmpY=in_cmpY,
                        out_cmpX=out_cmpX, out_cmpY=out_cmpY,
                        fft_w=max(1, args.fft_workers // args.workers))
        print(f" [Task34] phase3 parallel: workers={args.workers} "
              f"(child fft workers={pool_cfg['fft_w']})", flush=True)
        tpar = time.time()
        ctx = _mp.get_context('spawn')
        with ctx.Pool(processes=args.workers, initializer=_p3_worker_init,
                      initargs=(pool_cfg,)) as pool:
            for frame_idx, cropped, (tp_, tf_, tcr_) in pool.imap(
                    _p3_frame_task, range(nF), chunksize=1):
                ts_ = time.time()
                sum_freq += cropped
                if stack_n > 0:   # [Task36] imap 有序 ⇒ 累加顺序与串行一致
                    stack_freq += cropped
                    stack_cnt += 1
                    if stack_cnt == stack_n or frame_idx == nF - 1:
                        _stack_flush(stack_freq, stack_arr, stack_si, norm_factor,
                                     out_cmpY, out_cmpX, outW, args.neg_clamp,
                                     args.device, fft_workers=max(1, args.fft_workers))
                        stack_si += 1; stack_cnt = 0; stack_freq.fill(0)
                step_t['patch'].append(tp_); step_t['fft'].append(tf_)
                step_t['crop_ramp'].append(tcr_)
                frame_timing.append(time.time() - tpar)
                if frame_idx % 10 == 0 or frame_idx == nF - 1:
                    print(f" Frame {frame_idx+1:3d}/{nF}: {tp_+tf_+tcr_:.2f}s(w) "
                          f"+{time.time()-ts_:.3f}s(sum)", flush=True)
    else:
        for frame_idx in range(nF):
            tf0 = time.time()
            t1 = time.time()
            corrected = pf.correct(frames[frame_idx], sp_p_raw[frame_idx], block=args.block,
                                   interp=args.gather_mode)
            step_t['patch'].append(time.time() - t1)

            t2 = time.time()
            # [改动 3] float32 -> complex64，不做 float64 往返
            cfft = fft_rfft2(corrected, workers=args.fft_workers).astype(np.complex64)
            step_t['fft'].append(time.time() - t2)

            t3 = time.time()
            cropped = fourier_crop(cfft, in_cmpX, in_cmpY, out_cmpX, out_cmpY)
            # [改动 2] 相位斜坡只在裁剪后的小频谱上做
            cropped = ramp.apply(cropped, -sp_g_raw[frame_idx, 0], -sp_g_raw[frame_idx, 1])
            sum_freq += cropped
            if stack_n > 0:   # [Task36] 频域按帧序累加（与 sum_freq 同序）
                stack_freq += cropped
                stack_cnt += 1
                if stack_cnt == stack_n or frame_idx == nF - 1:
                    _stack_flush(stack_freq, stack_arr, stack_si, norm_factor,
                                 out_cmpY, out_cmpX, outW, args.neg_clamp,
                                 args.device, fft_workers=args.fft_workers)
                    stack_si += 1; stack_cnt = 0; stack_freq.fill(0)
            step_t['crop_ramp'].append(time.time() - t3)

            elapsed = time.time() - tf0; frame_timing.append(elapsed)
            if frame_idx % 10 == 0 or frame_idx == nF - 1:
                print(f" Frame {frame_idx+1:3d}/{nF}: {elapsed:.2f}s, ~{elapsed*(nF-1-frame_idx):.0f}s remaining", flush=True)

    med = {k: float(np.median(v)) for k, v in step_t.items()}
    print(f" Per-frame median(s): {med}  total/med={np.median(frame_timing):.3f}", flush=True)

    # ── 归一 ──
    sum_freq /= norm_factor
    if args.device == 'gpu':
        # [Task35] 小谱 irfft2 在卡上做，结果转回 host（后续输出数学与原版逐行同构）
        _inv = _XPM.fft_irfft2_batch(sum_freq, s=(out_cmpY, (out_cmpX - 1) * 2))
        output = _XPM.asnumpy(_inv.real.astype(np.float32))
        _XPM.free_mempool()
    else:
        output = fft_irfft2(sum_freq, s=(out_cmpY, (out_cmpX - 1) * 2), workers=args.fft_workers).real.astype(np.float32)
    output = output[:, :outW]
    output_flipped = output[::-1]
    if args.neg_clamp:
        output_flipped[output_flipped < 0] = 0                        # [M2] 原路径；默认不截
    output_stats = {'mean': float(output_flipped.mean()), 'std': float(output_flipped.std()),
                    'min': float(output_flipped.min()), 'max': float(output_flipped.max())}
    print(f"\n Output: {output_flipped.shape}, pixel={out_px:.3f}A, mean={output_stats['mean']:.4f}, "
          f"range=[{output_stats['min']:.4f},{output_stats['max']:.4f}]", flush=True)

    if not args.no_intermediates:
        np.save(os.path.join(out_dir, f'{uid}_aligned.npy'), output_flipped)
    mrc_path = os.path.join(out_dir, f'{uid}_aligned.mrc')
    write_mrc(output_flipped, mrc_path, pixel_size=out_px)
    mrc_size_mb = os.path.getsize(mrc_path) / 1e6
    print(f" Saved: {mrc_path} ({mrc_size_mb:.0f}MB)", flush=True)
    if stack_n > 0:   # [Task36] 栈 mrc（输出网格/dtype/头与主输出一致）
        stack_path = os.path.join(out_dir, f'{uid}_stack.mrc')
        _write_mrc3(stack_arr, stack_path, pixel_size=out_px)
        print(f" Saved: {stack_path} ({stack_arr.shape[0]} slices, N={stack_n}, "
              f"{os.path.getsize(stack_path)/1e6:.1f}MB)", flush=True)

    total_time = round(time.time() - t0, 1)
    report = {
        'stage': 'S4', 'uid': uid, 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'total_time_s': total_time, 'code': 'phase3_fast_v03_baton01dev01',
        'workers': int(args.workers),
        **({'device': args.device} if args.device == 'gpu' else {}),
        'baton01': {'gather_mode': args.gather_mode, 'neg_clamp': args.neg_clamp},
        'out_stack': int(args.out_stack),          # [Task36] OutStack（0=关）
        'trajectory_note': 'trajectory/aln 由 phase2 落盘（sp_global 定稿）',
        'global_params': {'raw_pixel_size': raw_px, 'frame_H': H, 'frame_W': W, 'n_frames': nF, 's1_dtype': str(frames.dtype)},
        'stage_params': {'output_bin': args.output_bin, 'xb': round(xb, 4), 'xb_source': xb_source,
                         'xcf_pixel_size': round(xcf_px, 4), 'output_pixel_size': out_px,
                         'norm_factor': norm_factor, 'n_patches': nPatches,
                         'stride': args.stride, 'block': args.block},
        'dimensions': {'input_frame': [H, W], 'fft_full_res_cmp': [in_cmpY, in_cmpX],
                       'output_cmp': [out_cmpY, out_cmpX], 'output_real': [outH, outW]},
        'shift_flow': {'sp_global_XCF_range_X': sp_g_range_x, 'sp_global_XCF_range_Y': sp_g_range_y,
                       'sp_global_RAW_RMS': round(sp_g_raw_rms, 3), 'xb_used': round(xb, 4)},
        'processing': {'frame_timing_mean_s': round(float(np.mean(frame_timing)), 2),
                       'frame_timing_std_s': round(float(np.std(frame_timing)), 2),
                       'step_median_s': med},
        'output': {'shape': list(output_flipped.shape), 'pixel_size': out_px,
                   'stats': output_stats, 'mrc_size_MB': round(mrc_size_mb, 1)},
    }
    with open(os.path.join(out_dir, f'{uid}_stage3_report.json'), 'w') as f: json.dump(report, f, indent=2)
    with open(os.path.join(out_dir, f'{uid}_phase3_metrics.json'), 'w') as f:
        json.dump({'uid': uid, 'time_s': total_time, 'H': H, 'W': W, 'xb': round(xb, 4),
                   'output_bin': args.output_bin, 'output_shape': list(output_flipped.shape)}, f, indent=2)
    print(f" Done: {total_time}s", flush=True)


def _check_field_against_template(pf, shifts_raw, centers_raw, bad_mask, W, H):
    """把粗网格升采样位移场与全分辨率参考 float64 场逐点比，并统计取整后索引不一致率。

    注意：stride=1 时本函数应给出 max|Δsh| ~ 1e-12（等价性证据）。
    """
    nPatches = shifts_raw.shape[0]
    xx = np.arange(W, dtype=np.float32); yy = np.arange(H, dtype=np.float32)[:, None]
    sx_acc = np.zeros((H, W), dtype=np.float64); sy_acc = np.zeros((H, W), dtype=np.float64)
    w_acc = np.zeros((H, W), dtype=np.float64)
    for pi in range(nPatches):
        if bad_mask[pi]:
            continue
        cx, cy = centers_raw[pi]
        dx = (xx - cx) / W; dy = (yy - cy) / H
        d2 = dx * dx + dy * dy
        mask = d2 < 0.36
        w = np.where(mask, np.exp(-100.0 * np.sqrt(d2, where=mask)), 0.0)
        sx_acc += w * shifts_raw[pi, 0]; sy_acc += w * shifts_raw[pi, 1]; w_acc += w
    shx = np.divide(sx_acc, w_acc, out=np.zeros_like(sx_acc), where=w_acc > 0)
    shy = np.divide(sy_acc, w_acc, out=np.zeros_like(sy_acc), where=w_acc > 0)
    fx, fy = pf.field_full(shifts_raw)
    dsx = np.abs(fx - shx); dsy = np.abs(fy - shy)
    ix_ref = np.clip(np.round(xx[None, :] - shx).astype(np.int32), 0, W - 1)
    iy_ref = np.clip(np.round(yy + 0 - shy).astype(np.int32), 0, H - 1)
    ix_new = np.clip(np.round(xx[None, :] - fx).astype(np.int32), 0, W - 1)
    iy_new = np.clip(np.round(yy + 0 - fy).astype(np.int32), 0, H - 1)
    bad = (ix_ref != ix_new) | (iy_ref != iy_new)
    print(f" [check-field] stride={pf.stride} max|dshx|={dsx.max():.3e} max|dshy|={dsy.max():.3e} "
          f"idx_mismatch={bad.mean():.3e}", flush=True)


if __name__ == '__main__':
    main()
