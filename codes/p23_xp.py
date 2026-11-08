#!/usr/bin/env python3
""" p23_xp.py — Task35 GPU 后端设备抽象层（xp = numpy | cupy）。

定位（棒 1 交付物 1）：
  · `--device gpu` 时 xp=cupy，`cpu` 时 xp=numpy（默认）。本模块只提供
    「执行设备/批处理方式」的等价实现，不改任何算法数学：
    所有 GPU 镜像件（移位器/评分核/gather/ramp/批量 FFT）逐操作复刻
    原版 numpy/scipy 语句的算子、操作数顺序与 dtype 流；
    在 numpy 后端（本机自测 `_g1_selftest.py`）下与原版**逐位一致**。
  · cupy 后端与 numpy 后端的差异仅来自三类底层实现差（见棒 1 报告
    「数学风险点」）：超越函数 ulp、FFT 算法、bincount 归约顺序——
    由任务书冻结判据（cc≥0.999 + ctf_cc |Δ|≤2e-4 + df 一致）在集群覆盖。

显存策略（P40 24GB 实测量级）：
  · phase2：xf 全谱栈驻留显存（nF×cxH×cxX complex64，典型样本 <1 GB）；
    候选批量临时 (4,cxH,cxX) 即用即弃，cupy 内存池自动复用；
    大阶段间隙调用 free_mempool() 归还池。
  · phase3：逐帧 gather→FFT→crop→ramp 在卡上流水，帧临时 ≈5×(H,W)
    float32（4096×5760 时 ≈470 MB）即用即弃；sum_freq 驻留显存按帧序累加；
    --workers 在 gpu 路径 = 帧上卡批大小（预传一批、算一批，重叠传输），
    默认 1 = 逐帧上卡；CPU 路径 workers 语义不变（Task34 进程/线程并行）。
  · 小数组（nF 轨迹、200-bin 径向谱尾段、抛物线拟合、WLS/PA）一律留
    CPU numpy（xp.asnumpy 转回），取舍理由见棒 1 报告。

红线：cpu 默认路径不经过本模块任何代码路径（p23_align/p23_refine 仅在
--device gpu 分支内 import 并调用本模块）；cpu 行为逐位不变。
"""
import os
import numpy as np

# ═══════════════════════════════════════════════════════════════
# 设备状态（模块级单例；进程内 set_device 一次）
# ═══════════════════════════════════════════════════════════════
_DEV = 'cpu'
_XP = np            # 默认 numpy（cpu / 本机自测双路径模拟）
_CUPY = None


def set_device(device):
    """设置执行设备。'gpu' 惰性 import cupy（失败即明确报错，不静默回退）。
    例外：环境变量 P23_XP_SIM=1 时进入「numpy 模拟 gpu」模式（_DEV='gpu' 但
    xp 仍为 numpy）——仅供无 GPU 本机对 --device gpu 代码路径做端到端接线
    自测（该模式下输出应与 cpu 路径逐位一致，见 _g1_selftest / 棒 1 报告）；
    集群正式作业严禁设置该变量。"""
    global _DEV, _XP, _CUPY
    device = str(device).lower()
    if device == _DEV:
        return _DEV
    if device == 'gpu':
        if os.environ.get('P23_XP_SIM', '').strip() == '1':
            print('[p23_xp] P23_XP_SIM=1：numpy 模拟 gpu 接线自测模式'
                  '（xp=numpy，仅限本机自测；集群禁用）', flush=True)
            _CUPY = None
            _XP = np
            _DEV = 'gpu'
            return _DEV
        try:
            import cupy as _cp
        except Exception as e:      # ImportError 或驱动缺失
            raise SystemExit(
                f"[p23_xp] --device gpu 需要 cupy（CUDA 12.x 构建）：import 失败 {e!r}；"
                f"本机无 GPU 时请用默认 --device cpu")
        try:
            _cp.cuda.Device(0).use()
            n_dev = _cp.cuda.runtime.getDeviceCount()
            props = _cp.cuda.runtime.getDeviceProperties(0)
            name = props.get('name', b'?')
            if isinstance(name, bytes):
                name = name.decode(errors='replace')
            free_b, total_b = _cp.cuda.runtime.memGetInfo()
            print(f"[p23_xp] device=gpu  cupy={_cp.__version__}  ndev={n_dev}  "
                  f"dev0={name}  mem_free={free_b/2**30:.1f}G/{total_b/2**30:.1f}G",
                  flush=True)
        except Exception as e:
            raise SystemExit(f"[p23_xp] CUDA 设备初始化失败：{e!r}")
        _CUPY = _cp
        _XP = _cp
        # [Task35·棒2·O6] FFT plan 缓存显式开启：build_xcf_stack / patch 批量
        # rfft2 / phase3 逐帧 rfft2 形状固定 ⇒ plan 规划一次全程复用。
        #（cupy 13 默认已开，这里显式声明防静默回退；numpy 后端无此概念。）
        try:
            _cp.fft.config.enable_caching(True)
        except Exception:
            pass
    else:
        _XP = np
        _CUPY = None
    _DEV = device
    return _DEV


def get_device():
    return _DEV


def is_gpu():
    return _DEV == 'gpu'


# [Task37 第三轮] patch 搜索回退 CPU 后的作用域开关：置位时 _pick_scan 的
# gpu 分派被挂起（同进程内「设备态=gpu 但本段搜索强制 host 实现」的场景，
# 即 main 的 patch 回退段）。作用域 = try/finally，段外不影响全帧/phase3。
_FORCE_HOST_SCAN = False


def set_force_host_scan(v):
    global _FORCE_HOST_SCAN
    _FORCE_HOST_SCAN = bool(v)


def host_scan_forced():
    return _FORCE_HOST_SCAN


def get_xp():
    """当前后端的 numpy 同构模块（cpu=numpy，gpu=cupy）。"""
    return _XP


def asarray(a):
    """host -> 当前设备（cpu 下为 no-op 拷贝语义等价）。"""
    return _XP.asarray(a)


def asnumpy(a):
    """device -> host（numpy 下等价 np.asarray，不复制）。"""
    if _CUPY is not None:
        return _CUPY.asnumpy(a)
    return np.asarray(a)


def free_mempool():
    """归还 cupy 内存池（大阶段间隙调用；numpy 下 no-op）。"""
    if _CUPY is not None:
        try:
            _CUPY.get_default_memory_pool().free_all_blocks()
            _CUPY.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass


def mem_info_str():
    if _CUPY is None:
        return 'cpu'
    free_b, total_b = _CUPY.cuda.runtime.memGetInfo()
    return f"mem_free={free_b/2**30:.1f}G/{total_b/2**30:.1f}G"


# ═══════════════════════════════════════════════════════════════
# FFT 派发（批量；cpu 后端回 scipy.fft 与原版同一实现，保证自测逐位）
# ═══════════════════════════════════════════════════════════════
def fft_rfft2_batch(X, workers=-1):
    """对末两轴做 rfft2，支持批 (B,H,W) -> (B,H,W//2+1) 与单帧 (H,W)。
    cpu 后端 = scipy.fft.rfft2（与原版 fft_rfft2 同一实现，workers 仅并行度）；
    gpu 后端 = cupy.fft.rfft2（float32 -> complex64，与 scipy 同为保精度语义）。"""
    if _CUPY is not None:
        return _CUPY.fft.rfft2(X, axes=(-2, -1))
    from scipy.fft import rfft2 as _sp
    return _sp(X, axes=(-2, -1), workers=workers)


def fft_irfft2_batch(X, s, workers=-1):
    """对末两轴做 irfft2（s=(n0,n1) 实域形状）。"""
    if _CUPY is not None:
        return _CUPY.fft.irfft2(X, s=s, axes=(-2, -1))
    from scipy.fft import irfft2 as _sp
    return _sp(X, s=s, axes=(-2, -1), workers=workers)


# ═══════════════════════════════════════════════════════════════
# GpuPhaseShifter —— p23_align.PhaseShifterFast 的 xp 镜像
#   逐操作复刻：eu/ev 复指数（float64 频率 × 相位 → complex128 exp →
#   astype complex64）→ 外积 → xcf 乘。批版 shift_batch 对 4 候选一次算。
# ═══════════════════════════════════════════════════════════════
class GpuPhaseShifter:
    __slots__ = ['xp', 'u', 'vf', 'Nx', 'Ny', 'cxX', 'cxH', 'u_d', 'vf_d']

    def __init__(self, cxX, cxH):
        xp = get_xp()
        self.xp = xp
        self.cxX = int(cxX); self.cxH = int(cxH)
        self.Nx = (self.cxX - 1) * 2
        self.Ny = self.cxH
        # 与 PhaseShifterFast.__init__ 同一构造（float64 u / vf 折返）
        self.u = np.arange(self.cxX, dtype=np.float64)
        v = np.arange(self.cxH, dtype=np.float64)
        self.vf = np.where(v > self.cxH // 2, v - self.cxH, v)
        # 上卡（cpu 后端 = 原样数组）
        self.u_d = xp.asarray(self.u)
        self.vf_d = xp.asarray(self.vf)

    def shift(self, xcf, sx, sy):
        """单候选；与 PhaseShifterFast.shift 逐操作同构。"""
        xp = self.xp
        # [Task35·dtype 纪律] 显式 float64（对齐 numpy 1.26 生产语义，见类注释/报告）
        fSX = np.float64(sx) * (2.0 * np.pi / self.Nx)
        fSY = np.float64(sy) * (2.0 * np.pi / self.Ny)
        eu = xp.exp(1j * (self.u_d * fSX)).astype(np.complex64)     # (cxX,)
        ev = xp.exp(1j * (self.vf_d * fSY)).astype(np.complex64)    # (cxH,)
        e = xp.multiply.outer(ev, eu)                               # (cxH,cxX)
        xp.multiply(xcf, e, out=e)
        return e

    def shift_batch(self, xcf, sxs, sys_):
        """B 候选批量：(B,cxH,cxX) complex64。逐操作与单候选版同构
        （外积的批化只是把标量 fSX 换成 (B,) 向量，逐元素数学不变）。"""
        xp = self.xp
        # [Task35·dtype 纪律] 显式 float64：批量（数组-标量）与单帧（标量-标量）
        # 的隐式提升在 numpy 1.26（value-based）/2.x（NEP50）下不同——1.26 里
        # np.float32 标量 × pyfloat=float64 而 float32 数组 × pyfloat=float32，
        # 2.x 里两者同为 float32。为与集群 1.26 生产参考逐位同源，双侧一律显式
        # float64（1.26 上逐位 no-op）。历史教训见 _g1_selftest T10 注释。
        sxs = np.ascontiguousarray(sxs, dtype=np.float64)
        sys_ = np.ascontiguousarray(sys_, dtype=np.float64)
        B = sxs.shape[0]
        fSX = sxs * (2.0 * np.pi / self.Nx)                          # (B,) float64
        fSY = sys_ * (2.0 * np.pi / self.Ny)
        u = self.u_d[None, :] * xp.asarray(fSX)[:, None]             # (B,cxX)
        vf = self.vf_d[None, :] * xp.asarray(fSY)[:, None]           # (B,cxH)
        eu = xp.exp(1j * u).astype(np.complex64)
        ev = xp.exp(1j * vf).astype(np.complex64)
        e = ev[:, :, None] * eu[:, None, :]                          # (B,cxH,cxX)
        X = xcf if xcf.ndim == 3 else xcf[None, :, :]
        xp.multiply(X, e, out=e)
        return e


# ═══════════════════════════════════════════════════════════════
# GpuFastCTFScorer —— FastCTFScorer 的 GPU 执行版
#   取舍（任务书指定）：径向 bincount 的大数组段（ps2d = real²+imag²、
#   N=cxH×cxX 散点归桶求和）上卡；200-bin 径向谱尾段（基线插值/峰加权求和）
#   为小数组，asnumpy 转回 CPU 用与原版逐行相同的 numpy 代码收尾。
#   批量 bincount = 索引偏移散拼（idx + b·nbins）单次 bincount；
#   numpy 后端下与逐候选 bincount **逐位一致**（同序累加），见 _g1_selftest。
#   [Task36·棒2·R1 负结果归档] 曾试验「stable-sort + add.reduceat 分段求和」
#   以消除 200-bin 原子争用：numpy 的 add.reduceat 段内是 **pairwise 求和**，
#   与 bincount 的严格顺序累加存在 1ulp 级差（实测 34/64 bin 不等），
#   违反「镜像件 vs 参考件逐位」纪律 ⇒ 如实放弃，保留 bincount
#   （cupy 原子序差归 GPU 执行差，由集群判据覆盖，与 FFT/超越函数同类）。
# ═══════════════════════════════════════════════════════════════
class GpuFastCTFScorer:
    """包装 FastCTFScorer（全部预计算在其 __init__ 内完成，与原版逐位同源）。"""

    def __init__(self, *args, **kw):
        from p23_score import FastCTFScorer
        self._fs = FastCTFScorer(*args, **kw)
        xp = get_xp()
        self.xp = xp
        self.nbins = int(self._fs._counts.shape[0])
        # 散点桶索引上卡（int64，bincount 语义一致；数值精确）
        # [Task35·棒2·O3-驻留] _bin_idx 与批量偏移 idx2 全程驻留显存、按 B 缓存：
        # 原实现每次扫描重建 (B,N) int64（global 尺寸 ≈94MB 写+读）；实际 B 只取
        # {1,4,5} 固定值 ⇒ 每个 B 只建一次（值逐元素恒同，逐位无差）。
        self._bin_idx_d = xp.asarray(self._fs._bin_idx.astype(np.int64).ravel())
        self._idx2_cache = {}

    def _idx2_for(self, B):
        """批量散点索引 idx + b·nbins（(B,N) int64，展平）——按 B 缓存驻留。"""
        z = self._idx2_cache.get(B)
        if z is None:
            xp = self.xp
            off = (xp.arange(B, dtype=np.int64) * self.nbins)[:, None]
            z = xp.ascontiguousarray((self._bin_idx_d[None, :] + off).ravel())
            self._idx2_cache[B] = z
        return z

    # —— 设备段：ps2d + 批量径向归桶 ——
    def _radial_sums_batch(self, X):
        """X: (B,cxH,cxX) complex64（设备）→ sums (B,nbins) float64（host）。
        ps2d 公式与 FastCTFScorer.fast_score 第 1 步逐操作相同。"""
        xp = self.xp
        ps2d = (X.real * X.real + X.imag * X.imag).astype(np.float64)
        B = X.shape[0]
        if B == 1:
            sums = xp.bincount(self._bin_idx_d, weights=ps2d.ravel(),
                               minlength=self.nbins)[None, :]
        else:
            # [Task35·棒2·O3] idx2 走缓存驻留（不再每次扫描重建）
            sums = xp.bincount(self._idx2_for(B), weights=ps2d.ravel(),
                               minlength=B * self.nbins)
            sums = sums.reshape(B, self.nbins)
        return asnumpy(sums)


    # —— CPU 段：200-bin 尾段（与原版 fast_score 第 2–4 步逐行相同，逐候选循环）——
    def _tail_scores(self, sums):
        fs = self._fs
        out = np.zeros(sums.shape[0], dtype=np.float64)
        f_step = fs._f_step
        for i in range(sums.shape[0]):
            nps = np.divide(sums[i], fs._counts, out=np.zeros_like(sums[i]),
                            where=fs._counts > 0)
            if fs._has_bl:
                baseline = np.interp(fs._all_idx, fs._vz, nps[fs._vz])
                nps = np.maximum(nps - baseline, 0.0)
            score = 0.0
            for pk in fs._peaks:
                lo = pk['_lo']; hi = pk['_hi_eff']
                score += float(np.sum(nps[lo:hi + 1] * fs._ctf2[lo:hi + 1]
                                      * fs._W[lo:hi + 1])) * f_step
            out[i] = score
        return out

    def fast_score_batch(self, X):
        """(B,cxH,cxX) → (B,) float64 host。"""
        return self._tail_scores(self._radial_sums_batch(X))

    def fast_score(self, xcf_avg):
        """单谱接口（与 FastCTFScorer.fast_score 同签名同返回）。"""
        return float(self.fast_score_batch(self.xp.asarray(xcf_avg)[None])[0])

    # 透传核元信息（p23_search 返回 kinfo / stats 用）
    def __getattr__(self, name):
        return getattr(self._fs, name)


# ═══════════════════════════════════════════════════════════════
# 批量 XCF 栈构建（phase2 Step0 镜像）与批量全局校正（correct_global_from_xf 镜像）
# ═══════════════════════════════════════════════════════════════
def build_xcf_stack(src, nF, H, W, cxH, cxX, norm_bin2, fft_workers=-1, batch=1):
    """p23_align.main Step0 的设备镜像：mmap 逐帧 -> bin2 -> rfft2 -> FourierCrop。
    逐操作复刻原循环（fbi 四路 stride 求和 ×0.25；/norm_bin2；上下半谱拷贝）。
    返回 xf (nF,cxH,cxX) complex64（当前设备）。batch = 帧上卡批大小（>=1）。
    cpu 后端（自测）：走 scipy.fft 与原版同一实现 ⇒ 与原循环逐位一致。"""
    xp = get_xp()
    xf = xp.zeros((nF, cxH, cxX), np.complex64)
    # 裁剪尺寸完全按原版语句在循环内由 ff 实际形状决定（不做任何推断）。
    # [Task35·棒2·O-Step0] bin2 上卡：原位深帧直传设备后 astype(float32) 再做
    # 同一四路 stride 求和表达式（左结合顺序逐字保留 ⇒ 逐位同）；
    # 省 host 端 ~57M 像素×6 op/帧（170sets ≈0.3–0.5s/帧），H2D 增量
    # （uint 原始 vs float32 bin2）由 PCIe 带宽吸收。numpy 后端 = 同式 host 运算。
    i = 0
    while i < nF:
        b = min(batch, nF - i)
        raw = np.empty((b, H, W), dtype=np.asarray(src[0]).dtype)
        for j in range(b):
            raw[j] = src[i + j]
        fr = xp.asarray(raw).astype(np.float32)
        del raw
        # 四路 stride 求和（批化；逐元素顺序与原单帧表达式逐字同构 ⇒ 逐位同）
        fbi = (fr[:, ::2, ::2] + fr[:, 1::2, ::2]
               + fr[:, ::2, 1::2] + fr[:, 1::2, 1::2]) * np.float32(0.25)
        del fr
        ff = fft_rfft2_batch(fbi, workers=fft_workers) / norm_bin2
        for j in range(b):
            f = ff[j]
            r = xp.zeros((cxH, cxX), np.complex64)
            cHj = min(cxH // 2, f.shape[0] // 2)
            cXj = min(cxX, f.shape[1])
            r[:cHj, :cXj] = f[:cHj, :cXj]
            if cxH - cHj > 0 and f.shape[0] - cHj > 0:
                r[cxH - cHj:, :cXj] = f[f.shape[0] - cHj:, :cXj]
            xf[i + j] = r
        i += b
    return xf


def correct_global_from_xf_gpu(xf, sp_xcf, cxH, xW, shifter, norm_bin2=1.0,
                               fft_workers=-1, batch=1):
    """p23_align.correct_global_from_xf 的设备镜像（逐操作复刻）：
    s2_xcf = sp_xcf − sp_xcf[n//2]；逐帧 shift → irfft2(s=(cxH,xW)).real × norm_bin2。
    返回 gc (nF,cxH,xW) float32（host）。"""
    n = xf.shape[0]
    s2_xcf = sp_xcf - sp_xcf[n // 2:n // 2 + 1]
    gc = np.zeros((n, cxH, xW), np.float32)
    i = 0
    while i < n:
        b = min(batch, n - i)
        sxb = -s2_xcf[i:i + b, 0]
        syb = -s2_xcf[i:i + b, 1]
        shifted = shifter.shift_batch(xf[i:i + b], sxb, syb)   # (B,cxH,cxX)
        inv = fft_irfft2_batch(shifted, s=(cxH, xW), workers=fft_workers)
        gc[i:i + b] = asnumpy(inv.real) * np.float32(norm_bin2)
        i += b
    return gc


def fourier_crop_dev(fft, in_cmpX, in_cmpY, out_cmpX, out_cmpY):
    """p23_refine.fourier_crop 的设备镜像（逐行同构，纯切片拷贝）。"""
    xp = get_xp()
    r = xp.zeros((out_cmpY, out_cmpX), dtype=np.complex64)
    cH = min(out_cmpY // 2, in_cmpY // 2); cX = min(out_cmpX, in_cmpX)
    r[:cH, :cX] = fft[:cH, :cX]
    if out_cmpY - cH > 0 and in_cmpY - cH > 0:
        r[out_cmpY - cH:, :cX] = fft[in_cmpY - cH:, :cX]
    return r


# ═══════════════════════════════════════════════════════════════
# PatchFieldGPU —— p23_refine.PatchField.correct 的设备镜像
#   预计算（Wmaps/粗网格/升采样索引）全部复用 CPU PatchField 实例
#   （构造数学逐位同源，不重算）；仅把 correct 的逐元素索引/插值/权重
#   数学搬到设备。位移场 field() 为小数组（yHc×xWc）留 CPU，与原版同一代码。
#   整帧一次算（原版行块循环仅为控内存；操作逐元素独立 ⇒ 分块不改变结果，
#   24GB 显存下整帧临时 ≈0.5GB 量级，安全）。
# ═══════════════════════════════════════════════════════════════
class PatchFieldGPU:
    def __init__(self, pf):
        """pf: p23_refine.PatchField（已按原版参数构造）。"""
        xp = get_xp()
        self.xp = xp
        self._pf = pf
        self.W = pf.W; self.H = pf.H
        self.i0_d = xp.asarray(pf.i0)
        self.fx_d = xp.asarray(np.asarray(pf.fx))
        self.j0_d = xp.asarray(pf.j0)
        self.fy_d = xp.asarray(np.asarray(pf.fy))
        self.xx_d = xp.asarray(pf.xx)
        self.yy_d = xp.asarray(pf.yy)

    def field_host(self, shifts_raw):
        """与 PatchField.field 完全同一份代码（host 小数组）。"""
        return self._pf.field(shifts_raw)

    def correct(self, frame_host, shifts_raw, interp='bilinear'):
        """单帧 gather（设备）。frame_host: (H,W) 原位深（uint8/uint16）。
        逐操作复刻 PatchField.correct（整帧一次； interp 两条分支同原版）。"""
        xp = self.xp
        pf = self._pf
        H, W = self.H, self.W
        a, b = self.field_host(shifts_raw)
        a_d = xp.asarray(np.asarray(a))
        b_d = xp.asarray(np.asarray(b))
        i0 = self.i0_d; fx = self.fx_d
        j0 = self.j0_d; fy = self.fy_d
        xx = self.xx_d[None, :]
        yy = self.yy_d[:, None]
        # 粗网格 y 插值 → x 插值（[改动 7] 同构；dtype 流与原版一致）
        cb_x = a_d[j0] * (1.0 - fy)[:, None] + a_d[j0 + 1] * fy[:, None]
        cb_y = b_d[j0] * (1.0 - fy)[:, None] + b_d[j0 + 1] * fy[:, None]
        sxb = cb_x[:, i0] * (1.0 - fx)[None, :] + cb_x[:, i0 + 1] * fx[None, :]
        syb = cb_y[:, i0] * (1.0 - fx)[None, :] + cb_y[:, i0 + 1] * fx[None, :]
        # [改动 8] subtract 原地
        xp.subtract(xx, sxb, out=sxb)
        xp.subtract(yy, syb, out=syb)
        if interp == 'bilinear':
            # [M1] 分数坐标双线性（clip 边缘语义同原版）
            xp.clip(sxb, 0.0, W - 1.0, out=sxb)
            xp.clip(syb, 0.0, H - 1.0, out=syb)
            ix0 = sxb.astype(np.int32)
            xp.minimum(ix0, np.int32(W - 2), out=ix0)
            iy0 = syb.astype(np.int32)
            xp.minimum(iy0, np.int32(H - 2), out=iy0)
            fxw = (sxb - ix0).astype(np.float32)
            fyw = (syb - iy0).astype(np.float32)
            w00 = ((1.0 - fxw) * (1.0 - fyw)).astype(np.float32)
            w10 = (fxw * (1.0 - fyw)).astype(np.float32)
            w01 = ((1.0 - fxw) * fyw).astype(np.float32)
            w11 = (fxw * fyw).astype(np.float32)
            xp.multiply(iy0, np.int32(W), out=iy0)
            off00 = iy0 + ix0
            off10 = iy0 + (ix0 + 1)
            off01 = (iy0 + np.int32(W)) + ix0
            off11 = (iy0 + np.int32(W)) + (ix0 + 1)
            src_f32 = xp.asarray(frame_host, dtype=np.float32).reshape(-1)
            out = src_f32[off00] * w00
            out += src_f32[off10] * w10
            out += src_f32[off01] * w01
            out += src_f32[off11] * w11
            return out.reshape(H, W)
        else:
            # 原 [改动 8] 整数路径：rint + clip + 展平 1D 偏移
            xp.rint(sxb, out=sxb)
            xp.clip(sxb, 0.0, W - 1, out=sxb)
            xp.rint(syb, out=syb)
            xp.clip(syb, 0.0, H - 1, out=syb)
            ix = sxb.astype(np.int32)
            iy = syb.astype(np.int32)
            xp.multiply(iy, np.int32(W), out=iy)
            xp.add(iy, ix, out=iy)
            src = xp.asarray(frame_host).reshape(-1)
            return src[iy].astype(np.float32).reshape(H, W)


# ═══════════════════════════════════════════════════════════════
# RampCroppedGPU —— p23_refine.RampCropped.apply 的设备镜像
#   U/V 频率网格复用 CPU RampCropped（构造逐位同源）；apply 逐操作复刻：
#   eu/ev 复指数（float32 频率 → complex64）→ 外积 → cropped 乘。
# ═══════════════════════════════════════════════════════════════
class RampCroppedGPU:
    __slots__ = ['xp', 'U_d', 'V_d', 'W', 'H']

    def __init__(self, ramp):
        """ramp: p23_refine.RampCropped（已按原版参数构造）。"""
        xp = get_xp()
        self.xp = xp
        self.W = ramp.W; self.H = ramp.H
        self.U_d = xp.asarray(ramp.U)
        self.V_d = xp.asarray(ramp.V)

    def apply(self, cropped, sx, sy):
        xp = self.xp
        # [Task35·dtype 纪律] 显式 float64（对齐 numpy 1.26 生产语义，同 shift_batch）
        # [Task35·dtype 纪律] 与参考件 RampCropped.apply 同式：fX float64 计算，
        # U(float32)×np.float32(fX) 显式钉 float32（= 1.26 生产隐式行为，两版本逐位同）
        fX = np.float64(sx) * (2.0 * np.pi / self.W)
        fY = np.float64(sy) * (2.0 * np.pi / self.H)
        eu = xp.exp(1j * (self.U_d * np.float32(fX))).astype(np.complex64).ravel()
        ev = xp.exp(1j * (self.V_d * np.float32(fY))).astype(np.complex64).ravel()
        e = xp.multiply.outer(ev, eu)
        xp.multiply(cropped, e, out=e)
        return e


# ═══════════════════════════════════════════════════════════════
# PhaseAlignerGPU —— p23_phase.PhaseAligner 的 xp 镜像（[Task36·棒2·R2]）
#   PA 成对估计上卡：whiten_w / pair_cc / two_stage_peak 的重算子
#   （abs²、conj×mul、irfft2、窗 argmax/布尔 gather）在设备执行；cc 图全程
#   驻留显存，仅窗内 ~200 值与 argmax 标量回 host。预计算数组复用 host
#   PhaseAligner 构造（逐位同源不重算）；64-bin 径向统计同 R1 走
#   stable-sort + reduceat（段内升序 == bincount 同序 ⇒ 逐位）。
#   adj 链的 pred 串行依赖原样保留（数学零改动）；numpy 后端下与参考件
#   逐位一致（_g1_selftest T11），cupy 后端差异仅 FFT/abs 实现差（判据覆盖）。
# ═══════════════════════════════════════════════════════════════
class PhaseAlignerGPU:
    def __init__(self, cxX, cxH, xW, pixel_a, df,
                 kv=300.0, cs_mm=2.7, amp_w=0.07, bfactor=150.0, whiten=True):
        import p23_phase as _pp
        self.xp = get_xp()
        xp = self.xp
        self._pa = _pp.PhaseAligner(cxX, cxH, xW, pixel_a, df, kv=kv, cs_mm=cs_mm,
                                    amp_w=amp_w, bfactor=bfactor, whiten=whiten)
        pa = self._pa
        self.cxX, self.cxH, self.xW = pa.cxX, pa.cxH, pa.xW
        self.whiten = pa.whiten
        self.stats = {}
        # 驻留：lag 网格 / CTF²（float64 (cxH,xW)）+ wbi（原序，per-pixel gather 用）
        self._LAGX_d = xp.asarray(pa._LAGX)
        self._LAGY_d = xp.asarray(pa._LAGY)
        self._CTF2_d = xp.asarray(pa._CTF2)
        self._wbi_d = xp.asarray(pa._wbi.astype(np.int64).ravel())
        # 64-bin 径向统计：xp.bincount（numpy 后端与参考件同函数同序 ⇒ 逐位；
        # cupy 原子序差归 GPU 执行差，判据覆盖——与评分核同一先例）

    def whiten_w(self, xf_i, xf_j):
        """与 PhaseAligner.whiten_w 逐操作同构（prof 段和走 reduceat）。"""
        xp = self.xp
        pa = self._pa
        pi = xp.abs(xf_i).astype(np.float64)
        pj = xp.abs(xf_j).astype(np.float64)
        p = (pi * pi + pj * pj) / 2.0
        prof = asnumpy(xp.bincount(self._wbi_d, weights=p.reshape(-1),
                                   minlength=pa._wcnt.shape[0])) / pa._wcnt
        band_bins = (pa._wbc >= _pp_F_LO()) & (pa._wbc <= _pp_F_HI())
        vmax = float(pa._c2b[band_bins].max())
        valley = pa._c2b < (0.15 * vmax)
        if int(valley.sum()) >= 2:
            nhat = np.interp(pa._wbc, pa._wbc[valley], prof[valley])
        else:
            nhat = np.full(prof.shape[0], float(prof.mean()))
        nhat = np.maximum(nhat, 1e-12 * float(prof.max()))
        nhat_d = xp.asarray(nhat)
        return self._CTF2_d / nhat_d[self._wbi_d].reshape(self.cxH, self.cxX)

    def pair_cc(self, xf_i, xf_j, w=None):
        """与 PhaseAligner.pair_cc 逐操作同构（irfft2 = np.fft 口径的 xp 等价）。"""
        xp = self.xp
        prod = xp.conj(xf_i) * xf_j
        if w is not None:
            prod = (prod * w).astype(np.complex128)
        if self.xp is np:
            return np.fft.irfft2(prod, s=(self.cxH, self.xW))
        return self.xp.fft.irfft2(prod, s=(self.cxH, self.xW))

    def _window_argmax(self, cc, center_lag, radius):
        """与 PhaseAligner._window_argmax 同构：mask/argmax 在设备，窗内值
        布尔 gather（行主序 == numpy 顺序）回 host 算 median/MAD。"""
        xp = self.xp
        dx = self._LAGX_d - center_lag[0]
        dy = self._LAGY_d - center_lag[1]
        m = (dx * dx + dy * dy) <= radius ** 2
        if not bool(m.any()):
            m = (dx * dx + dy * dy) <= (radius + 1.0) ** 2
        cm = xp.where(m, cc, -np.inf)
        idx = int(xp.argmax(cm))
        py = idx // self.xW
        px = idx - py * self.xW
        vals = asnumpy(cc[m])
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigma = 1.4826 * mad
        if sigma <= 0:
            sigma = float(np.std(vals))
        cc_pk = float(asnumpy(cc.reshape(-1)[idx]))
        q = (cc_pk - med) / sigma if sigma > 0 else 0.0
        return (int(py), int(px)), float(q)

    def two_stage_peak(self, cc, pred):
        """与 PhaseAligner.two_stage_peak 同构（粗窗→扩窗→细窗→log 抛物线）。"""
        import p23_phase as _pp
        pred = np.asarray(pred, dtype=np.float64)
        cl = (-pred[0], -pred[1])
        (py, px), q = self._window_argmax(cc, cl, _pp.W_COARSE)
        dh_int = np.array([-self._pa._sgn(px, self.xW), -self._pa._sgn(py, self.cxH)])
        if np.hypot(*(dh_int - pred)) > _pp.W_COARSE - 1.0:
            (py, px), q = self._window_argmax(cc, cl, 2.0 * _pp.W_COARSE)
            dh_int = np.array([-self._pa._sgn(px, self.xW), -self._pa._sgn(py, self.cxH)])
        cl2 = (float(asnumpy(self._LAGX_d[py, px])), float(asnumpy(self._LAGY_d[py, px])))
        (py, px), _ = self._window_argmax(cc, cl2, _pp.W_FINE)
        row = asnumpy(cc[py])
        col = asnumpy(cc[:, px])
        xpk = px + _pp._parab(int(px), self.xW, lambda i: row[i])
        ypk = py + _pp._parab(int(py), self.cxH, lambda i: col[i])
        dhat = np.array([-self._pa._sgn(xpk, self.xW), -self._pa._sgn(ypk, self.cxH)])
        return dhat, q

    def pair_estimate(self, xf_i, xf_j, pred):
        w = self.whiten_w(xf_i, xf_j) if self.whiten else None
        cc = self.pair_cc(xf_i, xf_j, w)
        return self.two_stage_peak(cc, pred)

    def estimate(self, xf):
        """与 PhaseAligner.estimate 逐行同构（xf 为设备栈；链级/帧级逻辑 host）。"""
        import p23_phase as _pp
        pa = self._pa
        nF = xf.shape[0]
        assert nF >= 2, 'nF >= 2 required'

        adj = []
        pred = np.zeros(2)
        for j in range(nF - 1):
            dh, q = self.pair_estimate(xf[j], xf[j + 1], pred)
            adj.append((j, j + 1, dh, q))
            pred = dh
        incs = np.array([p[2] for p in adj]) if adj else np.zeros((0, 2))
        s_adj = np.vstack([np.zeros((1, 2)), np.cumsum(incs, axis=0)])

        refs = []
        for j in range(1, nF):
            dh, q = self.pair_estimate(xf[0], xf[j], s_adj[j])
            refs.append((0, j, dh, q))
        s_ref = np.vstack([np.zeros((1, 2)),
                           np.array([p[2] for p in refs]) if refs else np.zeros((0, 2))])

        adj_alive, ref_alive, pairs_used, Q_adj_med, Q_ref_med = _pp._chain_gate(
            adj, refs, True)
        chain_dead = not (adj_alive or ref_alive)

        if pairs_used:
            Qall = np.array([p[3] for p in pairs_used])
            q_thresh = float(max(_pp.Q_FLOOR, _pp.KAPPA_MED * float(np.median(Qall))))
            Q_frame = np.zeros(nF)
            for j in range(nF):
                rel = [p[3] for p in pairs_used if p[0] == j or p[1] == j]
                Q_frame[j] = float(np.median(rel)) if rel else 0.0
            degraded = Q_frame < q_thresh
        else:
            q_thresh = float(_pp.Q_FLOOR)
            Q_frame = np.zeros(nF)
            degraded = np.ones(nF, bool)
        if chain_dead:
            degraded = np.ones(nF, bool)

        sp = _pp.wls_fuse(nF, pairs_used) if pairs_used else np.zeros((nF, 2))
        self.stats = dict(n_pairs=len(adj) + len(refs),
                        n_pairs_used=len(pairs_used),
                        q_thresh=q_thresh,
                        q_med=float(np.median([p[3] for p in adj + refs])),
                        q_min=float(min(p[3] for p in adj + refs)),
                        q_adj_med=Q_adj_med, q_ref_med=Q_ref_med,
                        adj_alive=bool(adj_alive), ref_alive=bool(ref_alive),
                        chain_dead=bool(chain_dead))
        return dict(mode='on', sp=sp, s_adj=s_adj, s_ref=s_ref,
                    Q_frame=Q_frame, degraded=degraded,
                    q_thresh=q_thresh, pairs=pairs_used,
                    pairs_all=adj + refs,
                    adj_alive=bool(adj_alive), ref_alive=bool(ref_alive),
                    chain_dead=bool(chain_dead))


def _pp_F_LO():
    import p23_phase as _pp
    return _pp.F_LO


def _pp_F_HI():
    import p23_phase as _pp
    return _pp.F_HI
