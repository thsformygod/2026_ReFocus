#!/usr/bin/env python3
""" Phase 2：P23 全帧 + per-patch 对齐 -> 指数量距离融合
    评分核可切换：

      --kernel-global {template,beff}   ← 全帧搜索用哪个核
      --kernel-patch  {template,beff}   ← per-patch 搜索用哪个核
      --df-init       {auto,scan}       ← 核内散焦初值来源
                                          auto = 内建 auto_df（200 bins, 1D 相关）
                                          scan = scan_df（3200 bins, CTF² 残差）
      --beff-*                          ← beff 核的窗/分箱/守卫参数

★ template 路径（kernel=template + df-init=auto）= 起点逐位基线路径。
★ 搜索规则 / 融合 / 落盘为固定实现。
★ beff 核返回 −B_eff（argmax ⇒ 越小越好），接口与 `FastCTFScorer.fast_score` 一致。

════════════════════════════════════════════════════════════════════
【时间一致性机制】

  T1 序贯预测初始化（--tc-init seq，默认）：帧 k 搜索起点 = 已解帧线性外推
     2·sp[k−1] − sp[k−2]；前向 pass 逐帧定位置（参考 = 已对齐帧和谱）。
     治大漂移丢失（每帧从 0 起步、8 轮动态范围 ~±3 Å，10655 型 55px 漂移追不上）。
  T2 二阶差分罚（--tc-lam λ，默认 1.0）：精修轮帧 k 轴扫描候选 c 的罚
     lamS·(d2[k−1]²+d2[k]²+d2[k+1]²)，lamS=λ·S·nF（S=序贯后平均谱得分，SUM 尺度
     推导同 _anchored_parabola_scan；S≤0 ⇒ 罚关闭守卫）。
     治 even-odd 抖动（12/12 案例 zigzag 高于基线）。

  退化：--tc-init indep --tc-lam 0 ⇒ Step 1 走基础 p23_search（逐位一致）。
════════════════════════════════════════════════════════════════════
"""
import sys, os, time, json, math, numpy as np

# [Task35] GPU 后端设备抽象层。cpu 默认路径**不进入**本模块任何 gpu 分支
# （模块级仅 import numpy，零副作用）；--device gpu 时由 main() set_device。
import p23_xp as _XPM

# ═══ [Task37 第四轮] 诊断探针（P23_DEBUG_CK=1 门控；默认零开销零输出）═══
# 只读：对关键中间量计算 md5/shape/dtype，逐行 JSONL 写 <out_dir>/ck_<device>.jsonl。
# 数值路径零改动；关闭时所有 _ck() 调用在第一行返回。
_CK = os.environ.get('P23_DEBUG_CK', '').strip() == '1'
_CK_FH = None
_CK_DEV = 'cpu'
_CK_N = 0


def _ck_init(out_dir, device):
    """main() 起始调用：打开 ck_<device>.jsonl（仅 P23_DEBUG_CK=1）。"""
    global _CK_FH, _CK_DEV, _CK_N
    _CK_DEV = str(device)
    _CK_N = 0
    if not _CK:
        return
    import hashlib
    _ck_hashlib = hashlib
    _CK_FH = open(os.path.join(out_dir, f'ck_{_CK_DEV}.jsonl'), 'w', encoding='utf-8')


def _ck_file(step, path):
    """文件级校验和（S1 npy 全量 md5，诊断作业可接受）。"""
    global _CK_N
    if not _CK or _CK_FH is None:
        return
    import hashlib
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    _CK_FH.write(json.dumps(dict(n=_CK_N, step=step, md5=h.hexdigest()),
                            ensure_ascii=False) + '\n')
    _CK_FH.flush()
    _CK_N += 1


def _ck(step, arr, idx=None):
    """数组/标量校验和（asnumpy 只读；不改数值）。"""
    global _CK_N
    if not _CK or _CK_FH is None:
        return
    import hashlib
    if not isinstance(arr, np.ndarray):
        arr = np.float64(arr)     # 标量 → 0-d float64（md5 稳定）
    else:
        arr = _XPM.asnumpy(arr)   # cupy → host（numpy 输入 no-op，只读）
    a = np.ascontiguousarray(arr)
    h = hashlib.md5(a.tobytes()).hexdigest()
    shape = list(a.shape)
    dtype = str(a.dtype)
    if step == 'scan_current':
        import os as _os
        _d = _os.path.dirname(_CK_FH.name)
        np.save(_os.path.join(_d, f'cur_{_CK_DEV}_{_CK_N}.npy'), a)
    rec = dict(n=_CK_N, step=step, md5=h, shape=shape, dtype=dtype)
    if a.size <= 8:
        rec['vals'] = [float(x) for x in a.ravel()]   # 诊断：小向量直接放值
    if idx is not None:
        rec['idx'] = int(idx)
    _CK_FH.write(json.dumps(rec, ensure_ascii=False) + '\n')
    _CK_FH.flush()
    _CK_N += 1


# [Task35] GPU 后端设备抽象层

# ═══════════════════════════════════════════════════════════════
# [Task34] --workers > 1 并行基础设施（默认 1 = 全部原串行路径，逐位不变）
#
#   · _SCAN_EXEC：候选级线程池（全帧搜索每帧每轴 4 个候选位移的评分）。
#     各候选互不依赖、fast_score/PhaseShifterFast.shift 均为纯只读计算，
#     每候选结果与串行逐位一致 ⇒ 搜索轨迹逐位一致。
#   · patch 搜索：patch 间无依赖，multiprocessing（spawn）进程池，结果逐位一致。
#   · fusion：帧间无依赖，线程池算每帧贡献、主线程按帧序累加，逐位一致。
#   · 全帧搜索**不做**帧级并行：帧 k 的扫描评分依赖帧 k-1 更新后的已对齐和谱 al，
#     属串行依赖，并行化 = 改变搜索语义（算法本质），红线禁止。
# ═══════════════════════════════════════════════════════════════
from concurrent.futures import ThreadPoolExecutor

_SCAN_EXEC = None          # None = 串行原路径（默认）；ThreadPoolExecutor = 并行
_P2_POOL_WORKERS = 1       # patch 进程池大小（仅 main() 里 workers>1 时使用）


def _thread_pool(workers):
    return ThreadPoolExecutor(max_workers=max(2, min(int(workers), 8)))

# ═══════════════════════════════════════════════════════════════
# smooth shifts — 3-point weighted moving average
# ═══════════════════════════════════════════════════════════════
def smooth_1d(arr, weight=0.5, protect=None):
    """3 点加权移动平均。`protect` 为 None 时与起点逐位相同；
    给 bool 数组时，protect[i]=True 的帧**跳过平滑**（保留原值）。"""
    n = arr.shape[0]
    if n <= 2 or weight >= 0.999:
        return arr.copy()
    w2 = 0.5 * (1.0 - weight)
    result = arr.copy()
    for i in range(1, n - 1):
        if protect is not None and protect[i]:
            continue
        result[i] = weight * arr[i] + w2 * (arr[i - 1] + arr[i + 1])
    return result


# ═══════════════════════════════════════════════════════════════
# 全帧位移离群检测 + 2×B 重对齐（默认关闭）
#   判据：原始位移偏离平滑曲线 > 1.5×IQR 判离群，离群帧用 2× B-factor 重新对齐，
#   仍显著不同则采信为真实位移（unblur/unbend 的 full-frame 思想，见 README「设计参照」）。
# ═══════════════════════════════════════════════════════════════
OUTLIER_IQR_K = 1.5      # 离群判据倍数（1.5×IQR，固定）
OUTLIER_B_MULT = 2.0     # 重对齐的 B-factor 倍数（2×，固定）


def detect_fullframe_outliers(sp, weight=0.5, k=OUTLIER_IQR_K):
    """对全帧轨迹 sp (nF,2) 做「偏离平滑曲线 > k×IQR」离群判定。

    残差模 dev[i] = ‖sp[i] − smooth_1d(sp, weight)[i]‖₂（x/y 欧氏，单位 = XCF px）；
    阈 thr = Q3 + k·IQR（IQR = Q3 − Q1，取 dev 的分布）。
    返回 (mask, stats)：mask[i]=True ⇒ 第 i 帧判离群。
    """
    sp = np.asarray(sp, np.float64)
    res = sp - smooth_1d(sp, weight)
    dev = np.sqrt((res ** 2).sum(axis=1))
    q1, q3 = np.percentile(dev, [25, 75])
    iqr = float(q3 - q1)
    thr = float(q3 + k * iqr)
    mask = dev > thr
    return mask, dict(q1=float(q1), q3=float(q3), iqr=iqr, thr=thr,
                      dev=dev, n_out=int(mask.sum()), weight=float(weight), k=float(k))


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p23_score as P23_mod
import p23_beff as BC
import p23_energy as M4   # M4 差分基线能量核（默认不启用）
import p23_phase as PA_MOD  # PhaseAligner 相位层

from p23_score import (
    FastCTFScorer, auto_df, parabola_scan_opt, fft_rfft2, fft_irfft2
)

try:
    DEFAULT_KV = P23_mod.KV
    DEFAULT_CS_MM = P23_mod.CS_MM
    DEFAULT_AMP = P23_mod.AMP
    DEFAULT_B_FACTOR = P23_mod.B_FACTOR
    DEFAULT_INIT_STEP = P23_mod.INIT_STEP
    DEFAULT_MIN_STEP = P23_mod.MIN_STEP
except AttributeError:
    DEFAULT_KV = 300.0; DEFAULT_CS_MM = 2.7; DEFAULT_AMP = 0.07; DEFAULT_B_FACTOR = 150.0
    DEFAULT_INIT_STEP = 1.0; DEFAULT_MIN_STEP = 0.3

# beff 核默认参数（＝Task01 口径）
BEFF_DEF = dict(nbins=3200, bin_mode='k', nsec=12, n_period=1.0, step_frac=0.25,
                z_min=2.0, guard='bad', guard_val=-1.0e3)


# ═══════════════════════════════════════════════════════════════
# [改动 4] PhaseShifterFast
# ═══════════════════════════════════════════════════════════════
class PhaseShifterFast:
    """与 P23_mod.PhaseShifter 逐点等价的提速版。

    参考 PhaseShifter：U,V = meshgrid(u, vf, indexing='ij')  # (cxX,cxH)
          phase = (U*fX + V*fY).astype(float32)
          e = cos(phase).T + 1j*sin(phase).T     # (cxH,cxX)，2*cxH*cxX 次超越函数
    本版：eu = exp(i·u·fX) (cxX,) ; ev = exp(i·vf·fY) (cxH,)
          e = outer(ev, eu)                      # (cxH,cxX)，2*(cxH+cxX) 次超越函数
    依据：exp(i(U fX + V fY)) = exp(i U fX)·exp(i V fY)（同一频率网格，只是不再转置）。
    """
    __slots__ = ['u', 'vf', 'Nx', 'Ny', 'cxX', 'cxH']

    def __init__(self, cxX, cxH):
        self.cxX = cxX; self.cxH = cxH
        self.Nx = (cxX - 1) * 2
        self.Ny = cxH
        self.u = np.arange(cxX, dtype=np.float64)
        v = np.arange(cxH, dtype=np.float64)
        self.vf = np.where(v > cxH // 2, v - cxH, v)

    def shift(self, xcf, sx, sy):
        # [Task35·dtype 纪律] 相位频率显式 float64：与集群生产环境 numpy 1.26 的
        # 标量-标量提升结果一致（np.float32 标量 × python float 在 1.26 下提升为
        # float64；numpy 2.x NEP50 下隐式得 float32）⇒ 显式钉 float64 消除版本差，
        # 1.26 上逐位 no-op。所有 shift/ramp 相位频率计算点同一纪律（见 _g1_selftest T10）。
        fSX = np.float64(sx) * (2.0 * np.pi / self.Nx)
        fSY = np.float64(sy) * (2.0 * np.pi / self.Ny)
        eu = np.exp(1j * (self.u * fSX)).astype(np.complex64)     # (cxX,)
        ev = np.exp(1j * (self.vf * fSY)).astype(np.complex64)    # (cxH,)
        e = np.multiply.outer(ev, eu)                             # (cxH,cxX)
        np.multiply(xcf, e, out=e)
        return e


class TransformRecorder:
    def __init__(self): self.steps = []

    def record(self, name, input_shape, output_shape, pixel_size=None, note=None):
        step = {'step': name, 'input': list(input_shape), 'output': list(output_shape)}
        if pixel_size is not None:
            if isinstance(pixel_size, (list, tuple)):
                step['pixel_in'] = pixel_size[0]; step['pixel_out'] = pixel_size[1]
            else: step['pixel_size_A'] = pixel_size
        if note: step['note'] = note
        self.steps.append(step)

    def to_list(self): return self.steps


def xcf_dims(W, H):
    fB = min(W / 2048., H / 2048.)
    if fB < 1: fB = 1.0
    xW = int(W / fB + 0.5); xH = int(H / fB + 0.5)
    cxH = (xH // 2) * 2; cxX = xW // 2 + 1
    xbX = (W // 2 + 1 - 1.0) / (cxX - 1.0) if cxX > 1 else 1.0
    xbY = float(H) / float(cxH); xb = max(xbX, xbY)
    return (cxH, xW), (cxH, cxX), xb


def write_mrc(data, path, pixel_size=1.0):
    import struct
    ny, nx = data.shape
    hdr = struct.pack('<iiii', nx, ny, 1, 2)
    hdr += struct.pack('<iiii', 0, 0, 0, 1); hdr += struct.pack('<ii', 1, 1)
    cells = (pixel_size * nx, pixel_size * ny, pixel_size)
    hdr += struct.pack('<fffffff', cells[0], cells[1], cells[2], 90.0, 90.0, 90.0, 1)
    hdr += struct.pack('<iii', 1, 2, 3)
    hdr += struct.pack('<fff', float(data.min()), float(data.max()), float(data.mean()))
    hdr += struct.pack('<ii', 0, 0)
    hdr += struct.pack('<f', pixel_size); hdr += struct.pack('<f', pixel_size); hdr += struct.pack('<f', pixel_size)
    hdr = hdr.ljust(1024, b'\x00')
    with open(path, 'wb') as f: f.write(hdr); f.write(data.astype(np.float32).tobytes())


def group_frames(data, group_n):
    if group_n <= 1: return data
    nF, *rest = data.shape
    nGroups = nF // group_n
    groups = [data[g * group_n:(g + 1) * group_n].mean(axis=0) for g in range(nGroups)]
    if nF % group_n: groups.append(data[-(nF % group_n):].mean(axis=0))
    return np.array(groups)


def interpolate_shifts(shifts_grouped, group_n, nF):
    if group_n <= 1: return shifts_grouped
    from scipy.interpolate import interp1d
    nG = shifts_grouped.shape[0]
    centers = np.clip(np.arange(nG) * group_n + group_n // 2, 0, nF - 1)
    x_new = np.arange(nF)
    flat = shifts_grouped.reshape(nG, -1)
    result_flat = np.zeros((nF, flat.shape[1]), dtype=shifts_grouped.dtype)
    for i in range(flat.shape[1]):
        f = interp1d(centers, flat[:, i], kind='linear', bounds_error=False, fill_value='extrapolate')
        result_flat[:, i] = f(x_new)
    return result_flat.reshape(nF, *shifts_grouped.shape[1:])


# ═══════════════════════════════════════════════════════════════
# [Task36] 轨迹输出（对标 mc3 OutAln；默认关 = 不写任何文件）
#   · <uid>_trajectory.txt：每帧「frame dx dy」，dx dy 单位 Å =
#     XCF-px 位移 × xcf_px（= raw_px × xb；即 raw-frame px × raw_px）。
#   · <uid>_aln.aln：mc3 OutAln 兼容文本格式。来源声明：本实现按
#     MotionCor2/3 OutAln 的文档约定（首行 = 帧数，其后每行
#     「帧号 dx dy」，位移 = 相对首帧的 raw-frame px，0 基帧号）实现；
#     未见集群 mc3 实际样例文件，格式细节以文档约定为准（mc3 Readme
#     -OutAlnFolder 项 / MotionCor2 UserManual）。
# ═══════════════════════════════════════════════════════════════
def write_trajectory(sp_xcf, path, xcf_px):
    """帧轨迹（Å）。sp_xcf=(nF,2) XCF-px 位移；dx dy = sp × xcf_px（Å）。"""
    sp = np.asarray(sp_xcf, np.float64)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write("# p23 trajectory — frame dx dy\n")
        f.write(f"# dx dy unit = Angstrom = XCF-px shift * xcf_px (= raw_px * xb);"
                f" xcf_px={xcf_px:.6f}\n")
        f.write("# frame dx_A dy_A\n")
        for i in range(sp.shape[0]):
            f.write(f"{i} {sp[i, 0] * xcf_px:.6f} {sp[i, 1] * xcf_px:.6f}\n")
    print(f" Saved: {path} ({sp.shape[0]} frames, Angstrom)", flush=True)


def write_aln_mc3(sp_xcf, path, xcf_px, xb):
    """mc3 OutAln 兼容格式（首行帧数；每行「帧号 dx dy」，dx dy = 相对首帧的
    raw-frame px（= XCF-px × xb），0 基帧号）。来源声明见上方模块注释。"""
    sp = np.asarray(sp_xcf, np.float64)
    rel = sp - sp[0:1]
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(f"{sp.shape[0]}\n")
        f.write("# p23 aln (MotionCor2/3 OutAln-compatible; per-doc convention, no "
                "real sample seen — see code comment)\n")
        f.write(f"# unit = raw-frame pixel; dx dy relative to frame 0; xb={xb:.6f} "
                f"xcf_px={xcf_px:.6f}\n")
        for i in range(sp.shape[0]):
            f.write(f"{i} {rel[i, 0] * xb:.6f} {rel[i, 1] * xb:.6f}\n")
    print(f" Saved: {path} ({sp.shape[0]} frames, raw-px, mc3-aln style)", flush=True)


# ═══════════════════════════════════════════════════════════════
# 【棒 4 新增】评分核工厂：template(fast_score) / beff(−B_eff) × df-init(auto/scan)
# ═══════════════════════════════════════════════════════════════
# [Task37·五轮] 评分核后端开关：默认 False ⇒ 设备为 gpu 即用 GpuFastCTFScorer
# （Task35 原语义，_g1 T2/T4/T5 依赖）。main() 在「决策链 host 化」（默认档的
# host 搜索、patch 段）置 True ⇒ 用 FastCTFScorer，与 CPU 路径逐位同源。
_FORCE_HOST_SCORER = False


def set_host_scorer(v):
    global _FORCE_HOST_SCORER
    _FORCE_HOST_SCORER = bool(v)


def get_host_scorer():
    return _FORCE_HOST_SCORER

def make_scorer(kind, xf, cxX, cxH, pixel_a, kv, cs, amp, bfactor, df_init, beff_cfg=None,
                inherit_dfs=None, tag='', log=print):
    """返回 (scorer, info)。info 里带 df / dfs，供 patch 级继承。"""
    if kind == 'template':
        if df_init == 'auto':
            df, cc, _ = auto_df(xf, pixel_a=pixel_a)
            src = f'auto_df(cc={cc:.4f})'
        else:
            df = BC.scan_df_single(cxH, cxX, pixel_a, np.mean(xf, axis=0), kv, cs, amp,
                                   band=BC.KW_BAND(beff_cfg))
            src = 'task01_scan_df(整谱单值)'
        # [Task35] gpu 执行版评分核（径向 bincount 上卡、谱尾段 CPU；预计算与
        # FastCTFScorer 同源同参数 ⇒ df/peaks/ctf2 与 CPU 版逐位一致）
        # [Task37·五轮] 评分核后端必须**跟随决策链**而非进程设备态：
        #   决策链 host 化（默认档 / patch 段）时必须用 FastCTFScorer，
        #   否则 host 搜索会用 GPU 打分（bincount 原子序 ⇒ 评分非逐位 ⇒ 候选翻选）。
        #   仅 --gpu-scan gpu 实验档才恢复 GpuFastCTFScorer。
        _host_scorer = _FORCE_HOST_SCORER or _XPM.get_device() != 'gpu'
        _fs_cls = FastCTFScorer if _host_scorer else _XPM.GpuFastCTFScorer
        fs = _fs_cls(df, cxH, cxX, pixel_a=pixel_a, kv=kv, cs_mm=cs,
                     amp_w=amp, bfactor=bfactor)
        info = dict(kind='template', df=float(df),
                    dfs=np.full(int((beff_cfg or {}).get('nsec', 12)), float(df)),
                    df_source=src)
        log(f"   [kernel] template  df={df:.1f} ({src})")
        return fs, info

    # ── m4（差分基线能量核 E=Σ_峰(峰顶窗谱均值 − 固定基线)，见 p23_energy.py）──
    if kind == 'm4':
        if inherit_dfs is not None:                      # patch 步：继承 global df（定案，见 RELAY）
            df = float(np.median(np.asarray(inherit_dfs, np.float64).ravel()))
            src = f'继承全局 df (med={df:.1f})'
        elif df_init == 'auto':                           # global 步：与 template 核同源 auto_df
            df, cc, _ = auto_df(xf, pixel_a=pixel_a)
            src = f'auto_df(cc={cc:.4f})'
        else:
            df = BC.scan_df_single(cxH, cxX, pixel_a, np.mean(xf, axis=0), kv, cs, amp,
                                   band=BC.KW_BAND(beff_cfg))
            src = 'task01_scan_df(整谱单值)'
        ref = np.mean(xf, axis=0).astype(np.complex64)    # 参考谱 = 未对齐帧平均（一次估计）
        fs = M4.M4Scorer(df, cxH, cxX, pixel_a=pixel_a, kv=kv, cs_mm=cs, amp_w=amp,
                         bfactor=bfactor, ref_xcf_avg=ref, tag=tag)
        info = dict(kind='m4', df=float(df),
                    dfs=np.full(int((beff_cfg or {}).get('nsec', 12)), float(df)),
                    df_source=src, n_bands=int(fs.stats['n_peaks']))
        log(f"   [kernel] m4  df={df:.1f} ({src})  n_bands={fs.stats['n_peaks']}")
        return fs, info

    # ── beff ──
    cfg = dict(BEFF_DEF); cfg.update(beff_cfg or {})
    kern = BC.BEffKernel(cxH, cxX, pixel_a, kv, cs, amp=amp,
                         band=BC.KW_BAND(cfg), nbins=cfg['nbins'], bin_mode=cfg['bin_mode'],
                         nsec=cfg['nsec'], n_period=cfg['n_period'],
                         step_frac=cfg['step_frac'], z_min=cfg['z_min'],
                         guard=cfg['guard'], guard_val=cfg['guard_val'], tag=tag)
    if inherit_dfs is not None:
        kern.dfs = np.asarray(inherit_dfs, np.float64).ravel().copy()
        if kern.dfs.size == 1:
            kern.dfs = np.full(kern.grid.nsec, float(kern.dfs[0]))
        kern.df_source = 'inherited'
        kern.df_med = float(np.median(kern.dfs))
        kern._build_windows()
        src = f"继承全局 dfs (med={kern.df_med:.0f})"
    elif df_init == 'auto':
        df, cc, _ = auto_df(xf, pixel_a=pixel_a)
        kern.dfs = np.full(kern.grid.nsec, float(df))
        kern.df_source = 'auto_df'
        kern.df_med = float(df)
        kern.df_info = dict(df_med=float(df), n_replaced=0, all_dfs=[float(df)] * kern.grid.nsec)
        kern._build_windows()
        src = f'auto_df(cc={cc:.4f}) → 广播到 {kern.grid.nsec} 扇区'
    else:
        kern.init_df_from_avg(np.mean(xf, axis=0))
        src = 'task01 逐扇区 scan_df'
    info = dict(kind='beff', df=float(kern.df_med if hasattr(kern, 'df_med')
                                      else kern.df_info['df_med']),
                dfs=kern.dfs.copy(), df_source=src,
                beff_grid=dict(cxH=kern.grid.cxH, cxX=kern.grid.cxX, pixel_a=pixel_a,
                               nbins=cfg['nbins'], bin_mode=cfg['bin_mode'],
                               nsec=cfg['nsec'], nwin=kern._W['nwin_raw']))
    log(f"   [kernel] beff({cfg['bin_mode']},{cfg['nbins']}bins,{cfg['nsec']}sec,"
        f"guard={cfg['guard']})  df_med={info['df']:.1f} ({src})  nwin={kern._W['nwin_raw']}")
    return kern, info


def _js(v):
    """把核信息里的 ndarray / numpy 标量转成可 JSON 序列化的形式。"""
    if isinstance(v, dict):
        return {k: _js(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_js(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


# ═══════════════════════════════════════════════════════════════
# p23_search（全帧搜索主体，只把 shifter / 评分核参数化）
# ═══════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════
# [Task34] 候选级并行扫描变体（_SCAN_EXEC 非 None 时被调用）
#   与串行版 parabola_scan_opt / _tc_parabola_scan 输出逐位一致：
#   4 个候选的 score 各自独立计算（fast_score 纯只读），仅执行结构并行。
# ═══════════════════════════════════════════════════════════════
def parabola_scan_opt_p(da, al, xf, sp, k, axis, fs, shifter, pixel_a, oc=None):
    """parabola_scan_opt 的 4 候选线程并行版（逐位一致）。"""
    ox, oy = sp[k, 0], sp[k, 1]
    if oc is None:
        oc = shifter.shift(xf[k], -ox, -oy)

    def _eval(d):
        if axis == 0:
            sx = ox + d / pixel_a
            sy = oy
        else:
            sx = ox
            sy = oy + d / pixel_a
        shifted = shifter.shift(xf[k], -sx, -sy)
        current = al - oc + shifted
        return fs.fast_score(current)

    scores = list(_SCAN_EXEC.map(_eval, da))
    y = np.array(scores)
    _ck('scan_y', y)   # [Task37 第四轮]
    x = np.array(da, dtype=float)

    idx = np.argmax(y)
    if idx == 0:
        x_fit = x[:3]
        y_fit = y[:3]
    elif idx == 3:
        x_fit = x[1:]
        y_fit = y[1:]
    else:
        x_fit = x[idx-1:idx+2]
        y_fit = y[idx-1:idx+2]

    M = np.vstack([x_fit**2, x_fit, np.ones_like(x_fit)]).T
    a, b, c = np.linalg.lstsq(M, y_fit, rcond=None)[0]

    if a < 0:
        vertex_x = -b / (2 * a)
        if vertex_x < da[0]: vertex_x = da[0]
        if vertex_x > da[-1]: vertex_x = da[-1]
        _ck('scan_ret', y[idx])   # [Task37 第四轮]
        return vertex_x, y[idx], oc
    else:
        _ck('scan_ret', y[idx])   # [Task37 第四轮]
        return da[idx], y[idx], oc


def _tc_parabola_scan_p(da, al, xf, sp, k, axis, fs, shifter, pixel_a, lamS):
    """_tc_parabola_scan 的 4 候选线程并行版（逐位一致）。
    罚项 _tc_d2_three 会临时改写 v[k] ⇒ 每候选用各自的 v 副本（nF 向量，拷贝廉价），
    值与串行版逐位一致。"""
    ox, oy = sp[k, 0], sp[k, 1]
    oc = shifter.shift(xf[k], -ox, -oy)
    v = sp[:, axis].astype(np.float64) if lamS > 0.0 else None

    def _eval(d):
        if axis == 0:
            sx = ox + d / pixel_a
            sy = oy
        else:
            sx = ox
            sy = oy + d / pixel_a
        shifted = shifter.shift(xf[k], -sx, -sy)
        current = al - oc + shifted
        sc = fs.fast_score(current)
        if lamS > 0.0:
            cand = sx if axis == 0 else sy
            sc = sc - lamS * _tc_d2_three(v.copy(), k, cand)
        return sc

    scores = list(_SCAN_EXEC.map(_eval, da))
    y = np.array(scores)
    _ck('scan_y', y)   # [Task37 第四轮]
    x = np.array(da, dtype=float)
    idx = np.argmax(y)
    if idx == 0:
        x_fit, y_fit = x[:3], y[:3]
    elif idx == 3:
        x_fit, y_fit = x[1:], y[1:]
    else:
        x_fit, y_fit = x[idx - 1:idx + 2], y[idx - 1:idx + 2]
    M = np.vstack([x_fit ** 2, x_fit, np.ones_like(x_fit)]).T
    a, b, c = np.linalg.lstsq(M, y_fit, rcond=None)[0]
    if a < 0:
        vertex_x = -b / (2 * a)
        if vertex_x < da[0]:
            vertex_x = da[0]
        if vertex_x > da[-1]:
            vertex_x = da[-1]
        _ck('scan_ret', y[idx])   # [Task37 第四轮]
        return vertex_x, y[idx], oc
    _ck('scan_ret', y[idx])   # [Task37 第四轮]
    return da[idx], y[idx], oc


def _pick_scan(kernel_fn, parallel_fn, *a, gpu_fn=None, **kw):
    """按执行设备/_SCAN_EXEC 选扫描实现：
    gpu（--device gpu）→ gpu_fn（4 候选 GPU 批量，值判据由集群覆盖）；
    cpu + _SCAN_EXEC → parallel_fn（Task34 线程并行，逐位一致）；
    cpu 串行 → kernel_fn（原路径，逐位基线）。串行版函数体零改动。"""
    if (gpu_fn is not None and _XPM.get_device() == 'gpu'
            and not _XPM.host_scan_forced()):
        return gpu_fn(*a, **kw)
    if _SCAN_EXEC is not None:
        return parallel_fn(*a, **kw)
    return kernel_fn(*a, **kw)



def p23_search(xf, cxX, cxH, rounds=8, pixel_a=1.040, shifter=None,
               init_step=DEFAULT_INIT_STEP, min_step=DEFAULT_MIN_STEP, verbose=False,
               score_mode='current', kernel='template', df_init='auto', beff_cfg=None,
               inherit_dfs=None, tag='', init_shifts=None, active_frames=None,
               bfactor_override=None):
    """★ 棒 1 新增三个**可选**参数，默认全 None ⇒ 行为与起点逐位一致：
      · init_shifts      (nF,2) 轨迹初值（None ⇒ 全 0，路径逐行未动）
      · active_frames    bool(nF)，只优化这些帧、其余帧冻结在 init_shifts（None ⇒ 全帧）
      · bfactor_override 覆盖评分核 B-factor（None ⇒ 用 P23_mod.B_FACTOR 原值）
    注意：bfactor_override **只**进 FastCTFScorer，不进 auto_df（df 估计保持同源）。"""
    if shifter is None: shifter = PhaseShifterFast(cxX, cxH)

    ctf_kv = getattr(P23_mod, 'KV', DEFAULT_KV)
    ctf_cs = getattr(P23_mod, 'CS_MM', DEFAULT_CS_MM)
    ctf_amp = getattr(P23_mod, 'AMP', DEFAULT_AMP)
    ctf_bfactor = getattr(P23_mod, 'B_FACTOR', DEFAULT_B_FACTOR)
    if bfactor_override is not None:
        ctf_bfactor = float(bfactor_override)

    nF = xf.shape[0]
    fs, kinfo = make_scorer(kernel, xf, cxX, cxH, pixel_a, ctf_kv, ctf_cs, ctf_amp,
                            ctf_bfactor, df_init, beff_cfg=beff_cfg,
                            inherit_dfs=inherit_dfs, tag=tag)

    if init_shifts is None:
        sp = np.zeros((nF, 2), np.float64)
    else:
        sp = np.asarray(init_shifts, np.float64).reshape(nF, 2).copy()
    st = np.full(nF, init_step)
    fr = np.zeros(nF, bool); sa = np.zeros(nF, int); pm = np.ones(nF, bool)
    if active_frames is not None:
        af = np.asarray(active_frames, bool).reshape(nF)
        fr = ~af                      # 非活跃帧从一开始就判「冻结」
    al = np.zeros((cxH, cxX), np.complex64)

    if init_shifts is None:
        for i in range(nF): al += shifter.shift(xf[i], 0, 0)
    else:
        for i in range(nF): al += shifter.shift(xf[i], -sp[i, 0], -sp[i, 1])

    if verbose:
        print(f"    [P23_Search] CTF Params: KV={ctf_kv}kV, Cs={ctf_cs}mm, Amp={ctf_amp}, B={ctf_bfactor}", flush=True)
        print(f"    [P23_Search] Search Params: InitStep={init_step}, MinStep={min_step}", flush=True)

    for r in range(1, rounds + 1):
        tr = time.time()
        active = [k for k in range(nF) if not fr[k]]
        if r > 1:
            mv = [k for k in active if pm[k]]
            if mv: active = mv

        max_dx = 0.0; max_dy = 0.0

        for k in active:
            if fr[k]: continue
            cs = float(st[k])
            da = [-cs, -cs / 3, +cs / 3, +cs]

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdx, _, oc = _pick_scan(parabola_scan_opt, parabola_scan_opt_p,
                                    da, al, xf, sp, k, 0, fs, shifter, pixel_a,
                                    gpu_fn=parabola_scan_opt_gpu)
            nsx = sp[k, 0] + bdx / pixel_a
            nc = shifter.shift(xf[k], -nsx, -oy)
            al = al - oc + nc; sp[k, 0] = nsx
            if abs(bdx) > max_dx: max_dx = abs(bdx)

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdy, _, oc = _pick_scan(parabola_scan_opt, parabola_scan_opt_p,
                                    da, al, xf, sp, k, 1, fs, shifter, pixel_a,
                                    gpu_fn=parabola_scan_opt_gpu)
            nsy = sp[k, 1] + bdy / pixel_a
            nc = shifter.shift(xf[k], -ox, -nsy)
            al = al - oc + nc; sp[k, 1] = nsy
            if abs(bdy) > max_dy: max_dy = abs(bdy)

            pm[k] = bool(abs(bdx) > 1e-6 or abs(bdy) > 1e-6)
            st[k] = max(min_step, cs * 0.7)
            if st[k] <= min_step + 1e-6: sa[k] += 1
            if sa[k] >= 3: fr[k] = True

        nfz = int(fr.sum())
        curr_score = fs.fast_score(al / nF)
        _ck('round_al', al)   # [Task37 第四轮]
        _ck('round_sp', sp)   # [Task37 第四轮]

        if verbose:
            rms_shift = np.sqrt(np.mean(sp ** 2))
            print(f"    [R{r}] Score={curr_score:.6e} | Active={len(active)}/{nF} | Frozen={nfz}/{nF} | RMS_Shift={rms_shift:.3f}px | Max_Delta=({max_dx:.3f},{max_dy:.3f}) | Time={time.time()-tr:.1f}s", flush=True)
        else:
            print(f" R{r}: score={curr_score:.6e} frozen={nfz}/{nF} ({time.time()-tr:.0f}s)", flush=True)

        if nfz == nF: break
    if hasattr(fs, 'stats'):
        kinfo['stats'] = dict(fs.stats)
    return sp.astype(np.float32), (al / nF).astype(np.complex64), kinfo


def outlier_realign_fullframe(xf, sp_global, cxX, cxH, pixel_a, shifter, rounds,
                              init_step, min_step, kernel='template', df_init='auto',
                              beff_cfg=None, verbose=False, smooth_weight=0.5,
                              tag='', log=print, scan_gpu=False):
    """【棒 1】全帧离群帧的 2×B 重对齐（`--outlier-realign 1` 时才被调用）。

    流程（严格照 `../Unbend_global-patch.md` 第 6 行）：
      1. 在**原始**全帧轨迹上判离群：dev > Q3 + 1.5·IQR（离群帧数 = 0 则直接返回）
      2. 离群帧用 **2× B-factor** 重新对齐：
         以原始轨迹为初值，只放开离群帧（其余帧冻结），B → 2×B，轮数与全帧搜索同
      3. 重对齐后**仍**满足 dev > Q3 + 1.5·IQR ⇒ 判为**真实位移**（`genuine`），
         交由调用方在后续 `smooth_1d` 中豁免（不做平滑），以示「采信」。

    返回 (sp_merged, info)：sp_merged 只改动离群帧；其余帧逐位不变。
    """
    nF = xf.shape[0]
    b0 = float(getattr(P23_mod, 'B_FACTOR', DEFAULT_B_FACTOR))
    mask, st0 = detect_fullframe_outliers(sp_global, smooth_weight)
    log(f" [棒1·离群检测] weight={smooth_weight:.2f} k={OUTLIER_IQR_K} "
        f"Q1={st0['q1']:.5f} Q3={st0['q3']:.5f} IQR={st0['iqr']:.5f} "
        f"thr={st0['thr']:.5f}px  >>> 离群帧 {st0['n_out']}/{nF} "
        f"idx={np.nonzero(mask)[0].tolist()}", flush=True)

    info = dict(nF=int(nF), n_out=st0['n_out'], idx=np.nonzero(mask)[0].tolist(),
                q1=st0['q1'], q3=st0['q3'], iqr=st0['iqr'], thr=st0['thr'],
                det_weight=float(smooth_weight), k=float(OUTLIER_IQR_K),
                dev_before=[float(x) for x in st0['dev']],
                b_before=b0, b_after=float(OUTLIER_B_MULT * b0),
                b_mult=OUTLIER_B_MULT, realigned=False, n_genuine=0,
                genuine_idx=[], dev_after=[], plain=False,
                delta_realign=[], delta_vs_smooth=[])
    if st0['n_out'] == 0:
        log(" [棒1·离群检测] 无离群帧 ⇒ 本机制在该片**无适用对象**，轨迹保持不变", flush=True)
        info['plain'] = True
        return np.asarray(sp_global, np.float32).copy(), info, None

    b1 = float(OUTLIER_B_MULT * b0)
    log(f" [棒1·重对齐] {st0['n_out']} 帧用 B={b1:.1f}（=2×{b0:.1f}）重对齐，"
        f"其余 {nF - st0['n_out']} 帧冻结在原始轨迹", flush=True)
    t0 = time.time()
    if scan_gpu:
        # [Task37·五轮] 仅 --gpu-scan gpu 实验档：同参数 GPU 镜像搜索
        # （kernel 须为 template，main 已守卫；shifter 须为 GpuPhaseShifter）
        sp_re, _, kinfo_re = p23_search_gpu(
            xf, cxX, cxH, rounds=rounds, pixel_a=pixel_a, shifter=shifter,
            init_step=init_step, min_step=min_step, verbose=verbose,
            kernel=kernel, df_init=df_init, beff_cfg=beff_cfg,
            init_shifts=sp_global, active_frames=mask,
            bfactor_override=b1, tag=tag)
    else:
        sp_re, _, kinfo_re = p23_search(
            xf, cxX, cxH, rounds=rounds, pixel_a=pixel_a, shifter=shifter,
            init_step=init_step, min_step=min_step, verbose=verbose,
            kernel=kernel, df_init=df_init, beff_cfg=beff_cfg,
            init_shifts=sp_global, active_frames=mask,
            bfactor_override=b1, tag=tag)
    log(f" [棒1·重对齐] 完成 {time.time()-t0:.1f}s", flush=True)

    sp_re = np.asarray(sp_re, np.float64)
    sp_old = np.asarray(sp_global, np.float64)
    merged = sp_old.copy()
    merged[mask] = sp_re[mask]

    # 重对齐后重新判定：仍超阈 ⇒ 真实位移
    mask2, st2 = detect_fullframe_outliers(merged, smooth_weight)
    genuine = mask & mask2
    oidx = np.nonzero(mask)[0]
    sm_merged = smooth_1d(merged, smooth_weight)
    info.update(realigned=True, n_genuine=int(genuine.sum()),
                genuine_idx=np.nonzero(genuine)[0].tolist(),
                dev_after=[float(x) for x in st2['dev']],
                thr_after=st2['thr'], q1_after=st2['q1'], q3_after=st2['q3'],
                iqr_after=st2['iqr'],
                delta_realign=[float(np.linalg.norm(sp_re[i] - sp_old[i])) for i in oidx],
                delta_vs_smooth=[float(np.linalg.norm(sp_re[i] - sm_merged[i])) for i in oidx],
                sp_before=sp_old[oidx].tolist(), sp_after=sp_re[oidx].tolist())
    for j, i in enumerate(oidx):
        log(f"   frame {i}: dev {st0['dev'][i]:.5f} → {st2['dev'][i]:.5f}px"
            f"  |Δshift|={info['delta_realign'][j]:.5f}px"
            f"  {'【仍离群 ⇒ 采信为真实位移】' if genuine[i] else '【已回到趋势内 ⇒ 判原值为伪跳变】'}",
            flush=True)
    return merged.astype(np.float32), info, genuine


def correct_global_from_xf(xf, sp_xcf, cxH, xW, shifter, fft_workers=-1, norm_bin2=1.0):
    n = xf.shape[0]
    s2_xcf = sp_xcf - sp_xcf[n // 2:n // 2 + 1]
    gc = np.zeros((n, cxH, xW), np.float32)
    for i in range(n):
        shifted = shifter.shift(xf[i], -s2_xcf[i, 0], -s2_xcf[i, 1])
        gc[i] = fft_irfft2(shifted, s=(cxH, xW), workers=fft_workers).real * np.float32(norm_bin2)
    return gc


def compute_patch_centers(xW, cxH, nX=5, nY=5):
    psX = xW // nX // 2 * 2; psY = cxH // nY // 2 * 2
    centers = np.zeros((nX * nY, 2), np.int32)
    starts = np.zeros((nX * nY, 2), np.int32)
    for i in range(nX * nY):
        x = i % nX; y = i // nX
        lcx = int((x + 0.5) * psX); lcy = int((y + 0.5) * psY)
        sx = max(0, min(lcx - psX // 2, xW - psX))
        sy = max(0, min(lcy - psY // 2, cxH - psY))
        starts[i] = [sx, sy]; centers[i] = [sx + psX // 2, sy + psY // 2]
    return starts, centers, psX, psY


# ── 按输出像素（Å）定 patch 尺寸（定值；unbend 同款规则，见 README「设计参照」）──
def rule_patch_size(out_px_A):
    if out_px_A < 0.5:
        return 1024
    elif out_px_A <= 2.0:
        return 512
    else:
        s = 512.0 * out_px_A
        return int(math.ceil(s / 16.0) * 16)   # 上取整到 16 的倍数


def compute_patch_centers_rule(xW, cxH, psize, max_count=25):
    """按物理尺度定 patch：固定 patch 尺寸 psize，NPx,NPy = ceil(图像/patch)。
    硬约束：若规则给出的 patch 数 > max_count，保持 patch 尺寸、只提高重叠率（步长<尺寸），绝不缩小 patch。"""
    step = psize
    nPX = max(1, int(math.ceil(xW / step)))
    nPY = max(1, int(math.ceil(cxH / step)))
    if nPX * nPY > max_count:
        # 提高重叠率：缩小步长（< patch 尺寸），patch 尺寸不变
        step = max(1, int(psize * 3 // 4))   # 25% 重叠
        nPX = max(1, int(math.ceil((xW - psize) / step)) + 1)
        nPY = max(1, int(math.ceil((cxH - psize) / step)) + 1)
    ps = int(psize // 2 * 2)
    starts = []; centers = []
    for yi in range(nPY):
        for xi in range(nPX):
            sx = max(0, min(xi * step, xW - ps))
            sy = max(0, min(yi * step, cxH - ps))
            starts.append([sx, sy]); centers.append([sx + ps // 2, sy + ps // 2])
    return np.array(starts, np.int32), np.array(centers, np.int32), ps, ps, nPX, nPY


def p23_patch_search(patch_real, p_cmpY, p_cmpX, rounds=6, pixel_a=1.040, shifter=None,
                     init_step=DEFAULT_INIT_STEP, min_step=DEFAULT_MIN_STEP, verbose=False,
                     score_mode='current', kernel='template', df_init='auto', beff_cfg=None,
                     inherit_dfs=None, tag=''):
    nF = patch_real.shape[0]
    p_xcf = np.zeros((nF, p_cmpY, p_cmpX), np.complex64)
    for i in range(nF):
        p_xcf[i] = (fft_rfft2(patch_real[i]) / (p_cmpY * (p_cmpX - 1) * 2)).astype(np.complex64)
    _ck('patch_pxcf', p_xcf)   # [Task37 第四轮]

    sp, _, kinfo = p23_search(p_xcf, p_cmpX, p_cmpY, rounds=rounds, pixel_a=pixel_a,
                              shifter=shifter, init_step=init_step, min_step=min_step,
                              verbose=verbose, score_mode=score_mode, kernel=kernel,
                              df_init=df_init, beff_cfg=beff_cfg,
                              inherit_dfs=inherit_dfs, tag=tag)
    return sp, kinfo


# ═══════════════════════════════════════════════════════════════
# 【Task16 棒 3】m4 先验锚定搜索（位移先验正则；单一机制，全片统一，无数据集开关）
#
# 根因（out/diag_00249.md）：低对比片上，未对齐平均的高频"噪底"含大量逐帧相干的
# 静态背景（探测器固定图形等），真对齐会打散它 ⇒ m4 固定基线能量面系统性偏好不对齐
# （00249: E(未对齐) − E(v08真对齐) = +30%），自由搜索"正确地"停在零附近 ⇒ CC 崩坏。
# 4441 无此病（六带响应全正，m4 自由搜出 +0.008）。
#
# 修复（任务书允许方向之三：与 v08 初轨迹的位移先验正则）：
#   E_pen(sp) = E_m4(al(sp)) − μ · S · mean_k ‖sp_k − sp0_k‖²
#   · sp0 = template 核初轨迹（管线内同跑生成，只读 Movies，R1 合规）
#   · S  = E_m4(先验轨迹下的平均谱)——按每次搜索自身定标，跨片无量纲统一
#   · μ  = 全局常数（门内 3 部网格 {0.25,0.5,1.0} 预注册选定后冻结，见 RELAY）
#   · 能量面可信处（4441，梯度 ~1·S/px²）精修在 μ 之内保留；
#     病态处（00249，向错方向梯度 ~0.2·S/px²）被锚定在先验附近 ⇒ dCC≈0
#   · 退化守卫（统一规则）：n_bands=0 或 S≤0 ⇒ 先验原样返回，不做精修
# ═══════════════════════════════════════════════════════════════
M4_ANCHOR_MU_DEFAULT = 0.5


def _anchored_parabola_scan(da, al, xf, sp, k, axis, fs, shifter, pixel_a, prior, muS_nF):
    """parabola_scan_opt 的锚定版：候选罚分 = fast_score − μ·S·nF·‖候选偏离先验‖²。
    ★ 尺度（2026-09-26 bugfix）：本扫描与 parabola_scan_opt 同口径，fast_score 吃的是
      SUM 尺度谱（al 为 nF 帧之和，fast_score(nF·X)=nF²·fast_score(X)），故 k 帧罚项在
      SUM 尺度 = μ·S·nF·‖cand−prior‖²（对应平均尺度目标 E_avg − μ·S·mean_k‖Δk‖²）。
      第一版误写成 μ·S/nF（差 nF² 倍，锚定失效，门内网格 μ-无关性暴露后修正）。
    只计 frame k 的罚项（其余帧的罚项在本次单帧扫描中为常数，不影响 argmax/顶点）。
    parabola_scan_opt 本体未改动（本函数为独立实现）。"""
    scores = []
    shifts_test = []
    ox, oy = sp[k, 0], sp[k, 1]
    oc = shifter.shift(xf[k], -ox, -oy)
    for d in da:
        if axis == 0:
            sx = ox + d / pixel_a
            sy = oy
        else:
            sx = ox
            sy = oy + d / pixel_a
        shifted = shifter.shift(xf[k], -sx, -sy)
        current = al - oc + shifted
        pen = muS_nF * ((sx - prior[k, 0]) ** 2 + (sy - prior[k, 1]) ** 2)
        scores.append(fs.fast_score(current) - pen)
        shifts_test.append(d)
    y = np.array(scores)
    x = np.array(shifts_test)
    idx = np.argmax(y)
    if idx == 0:
        x_fit, y_fit = x[:3], y[:3]
    elif idx == 3:
        x_fit, y_fit = x[1:], y[1:]
    else:
        x_fit, y_fit = x[idx - 1:idx + 2], y[idx - 1:idx + 2]
    M = np.vstack([x_fit ** 2, x_fit, np.ones_like(x_fit)]).T
    a, b, c = np.linalg.lstsq(M, y_fit, rcond=None)[0]
    if a < 0:
        vertex_x = -b / (2 * a)
        if vertex_x < da[0]:
            vertex_x = da[0]
        if vertex_x > da[-1]:
            vertex_x = da[-1]
        return vertex_x, y[idx], oc
    return shifts_test[idx], y[idx], oc


def p23_search_anchored(xf, cxX, cxH, rounds=8, pixel_a=1.040, shifter=None,
                        init_step=DEFAULT_INIT_STEP, min_step=DEFAULT_MIN_STEP,
                        kernel='m4', df_init='auto', beff_cfg=None, inherit_dfs=None,
                        prior=None, mu=M4_ANCHOR_MU_DEFAULT, tag='', log=print):
    """m4 先验锚定搜索：init = prior（template 初轨迹）；轮次/冻结时刻表与 p23_search 同构。"""
    nF = xf.shape[0]
    prior = np.asarray(prior, np.float64).reshape(nF, 2)
    if shifter is None:
        shifter = PhaseShifterFast(cxX, cxH)

    ctf_kv = getattr(P23_mod, 'KV', DEFAULT_KV)
    ctf_cs = getattr(P23_mod, 'CS_MM', DEFAULT_CS_MM)
    ctf_amp = getattr(P23_mod, 'AMP', DEFAULT_AMP)
    ctf_bfactor = getattr(P23_mod, 'B_FACTOR', DEFAULT_B_FACTOR)
    fs, kinfo = make_scorer(kernel, xf, cxX, cxH, pixel_a, ctf_kv, ctf_cs, ctf_amp,
                            ctf_bfactor, df_init, beff_cfg=beff_cfg,
                            inherit_dfs=inherit_dfs, tag=tag)
    sp = prior.copy()
    al = np.zeros((cxH, cxX), np.complex64)
    for i in range(nF):
        al += shifter.shift(xf[i], -sp[i, 0], -sp[i, 1])
    S = fs.fast_score(al / nF)
    nb = int(kinfo.get('n_bands', 0))
    log(f"   [m4-anchor] S=E(prior)={S:.4e}  n_bands={nb}  mu={mu:.2f}")
    if nb == 0 or S <= 0.0:
        log("   [m4-anchor] 能量面退化（n_bands=0 或 S<=0）⇒ 先验原样返回（不精修）")
        kinfo.update(anchored=False, S=float(S), mu=float(mu), n_moved=0, dev_med=0.0)
        return sp.astype(np.float32), (al / nF).astype(np.complex64), kinfo

    muS = mu * S * nF
    st = np.full(nF, init_step)
    fr = np.zeros(nF, bool)
    sa = np.zeros(nF, int)
    pm = np.ones(nF, bool)
    for r in range(1, rounds + 1):
        tr = time.time()
        active = [k for k in range(nF) if not fr[k]]
        if r > 1:
            mv = [k for k in active if pm[k]]
            if mv:
                active = mv
        for k in active:
            if fr[k]:
                continue
            cs = float(st[k])
            da = [-cs, -cs / 3, +cs / 3, +cs]

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdx, _, oc = _anchored_parabola_scan(da, al, xf, sp, k, 0, fs, shifter,
                                                 pixel_a, prior, muS)
            nsx = sp[k, 0] + bdx / pixel_a
            nc = shifter.shift(xf[k], -nsx, -oy)
            al = al - oc + nc
            sp[k, 0] = nsx

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdy, _, oc = _anchored_parabola_scan(da, al, xf, sp, k, 1, fs, shifter,
                                                 pixel_a, prior, muS)
            nsy = sp[k, 1] + bdy / pixel_a
            nc = shifter.shift(xf[k], -ox, -nsy)
            al = al - oc + nc
            sp[k, 1] = nsy

            pm[k] = bool(abs(bdx) > 1e-6 or abs(bdy) > 1e-6)
            st[k] = max(min_step, cs * 0.7)
            if st[k] <= min_step + 1e-6:
                sa[k] += 1
            if sa[k] >= 3:
                fr[k] = True
        nfz = int(fr.sum())
        dev2 = float(np.mean(np.sum((sp - prior) ** 2, axis=1)))
        raw = fs.fast_score(al / nF)
        _ck('anchored_round_al', al)   # [Task37 第四轮]
        _ck('anchored_round_sp', sp)   # [Task37 第四轮]
        log(f" R{r}: raw={raw:.6e} pen={mu * S * dev2:.3e} dev2={dev2:.5f} "
            f"frozen={nfz}/{nF} ({time.time() - tr:.0f}s)")
        if nfz == nF:
            break
    dev = np.linalg.norm(sp - prior, axis=1)
    kinfo.update(anchored=True, S=float(S), mu=float(mu),
                 n_moved=int((dev > 1e-4).sum()), dev_med=float(np.median(dev)),
                 dev_max=float(dev.max()))
    if hasattr(fs, 'stats'):
        kinfo['stats'] = dict(fs.stats)
    return sp.astype(np.float32), (al / nF).astype(np.complex64), kinfo


def p23_patch_search_anchored(patch_real, p_cmpY, p_cmpX, rounds=6, pixel_a=1.040, shifter=None,
                              init_step=DEFAULT_INIT_STEP, min_step=DEFAULT_MIN_STEP,
                              kernel='m4', df_init='auto', beff_cfg=None, inherit_dfs=None,
                              prior=None, mu=M4_ANCHOR_MU_DEFAULT, tag=''):
    nF = patch_real.shape[0]
    p_xcf = np.zeros((nF, p_cmpY, p_cmpX), np.complex64)
    for i in range(nF):
        p_xcf[i] = (fft_rfft2(patch_real[i]) / (p_cmpY * (p_cmpX - 1) * 2)).astype(np.complex64)
    _ck('patch_m4_pxcf', p_xcf)   # [Task37 第四轮]
    sp, _, kinfo = p23_search_anchored(p_xcf, p_cmpX, p_cmpY, rounds=rounds, pixel_a=pixel_a,
                                       shifter=shifter, init_step=init_step, min_step=min_step,
                                       kernel=kernel, df_init=df_init, beff_cfg=beff_cfg,
                                       inherit_dfs=inherit_dfs, prior=prior, mu=mu, tag=tag)
    return sp, kinfo


# ═══════════════════════════════════════════════════════════════
# 【Task25 棒 2】轨迹时间一致性：T1 序贯预测初始化 + T2 二阶差分罚
#   （p23_search / parabola_scan_opt 本体未动）
#
#   目标（平均谱尺度）： maximize  E(s) − λ·mean_k‖d2_k‖²
#     E(s) = fast_score( mean_i shift(xf_i, −s_i) )，  d2_k = s_{k−1}−2s_k+s_{k+1}
#   SUM 尺度实现（fast_score(al)=nF²·E，al 为 nF 帧之和；与棒 1 _anchored_parabola_scan
#   同口径推导）：帧 k 单轴扫描只影响罚中 k−1/k/k+1 三项 ⇒
#     pen(c) = λ·S·nF · ( d2[k−1]² + d2[k]² + d2[k+1]² )（该轴分量，XCF px）
#     S = fast_score( 序贯 pass 后平均谱 )，S≤0 ⇒ 罚关闭（守卫，同 m4 惯例）
# ═══════════════════════════════════════════════════════════════
TC_LAM_DEFAULT = 1.0


def _tc_d2_three(v, k, cand):
    """帧 k 该轴取绝对值 cand 时，涉及 s_k 的三个二阶差分项平方和（边界处跳过不完整项）。
    v: (nF,) float64 该轴当前位移；只读（临时替换后还原）。"""
    n = v.shape[0]
    s = 0.0
    old = v[k]
    v[k] = cand
    try:
        for j in (k - 1, k, k + 1):
            if 0 <= j - 1 and j + 1 <= n - 1:
                s += (v[j - 1] - 2.0 * v[j] + v[j + 1]) ** 2
    finally:
        v[k] = old
    return s


def _tc_parabola_scan(da, al, xf, sp, k, axis, fs, shifter, pixel_a, lamS):
    """parabola_scan_opt 的 T2 罚版（lamS=0 时罚为零）。
    候选打分 = fast_score(current) − lamS·_tc_d2_three(sp[:,axis], k, cand)。"""
    scores = []
    shifts_test = []
    ox, oy = sp[k, 0], sp[k, 1]
    oc = shifter.shift(xf[k], -ox, -oy)
    v = sp[:, axis].astype(np.float64) if lamS > 0.0 else None
    for d in da:
        if axis == 0:
            sx = ox + d / pixel_a
            sy = oy
        else:
            sx = ox
            sy = oy + d / pixel_a
        shifted = shifter.shift(xf[k], -sx, -sy)
        current = al - oc + shifted
        _ck('scan_current', current, idx=len(scores))   # [Task37 第四轮·临时]
        sc = fs.fast_score(current)
        if lamS > 0.0:
            cand = sx if axis == 0 else sy
            sc = sc - lamS * _tc_d2_three(v, k, cand)
        scores.append(sc)
        shifts_test.append(d)
    y = np.array(scores)
    _ck('scan_y', y)   # [Task37 第四轮]
    x = np.array(shifts_test)
    idx = np.argmax(y)
    if idx == 0:
        x_fit, y_fit = x[:3], y[:3]
    elif idx == 3:
        x_fit, y_fit = x[1:], y[1:]
    else:
        x_fit, y_fit = x[idx - 1:idx + 2], y[idx - 1:idx + 2]
    M = np.vstack([x_fit ** 2, x_fit, np.ones_like(x_fit)]).T
    a, b, c = np.linalg.lstsq(M, y_fit, rcond=None)[0]
    if a < 0:
        vertex_x = -b / (2 * a)
        if vertex_x < da[0]:
            vertex_x = da[0]
        if vertex_x > da[-1]:
            vertex_x = da[-1]
        _ck('scan_ret', y[idx])   # [Task37 第四轮]
        return vertex_x, y[idx], oc
    _ck('scan_ret', y[idx])   # [Task37 第四轮]
    return shifts_test[idx], y[idx], oc


def p23_search_seq(xf, cxX, cxH, rounds=8, pixel_a=1.040, shifter=None,
                   init_step=DEFAULT_INIT_STEP, min_step=DEFAULT_MIN_STEP,
                   kernel='template', df_init='auto', beff_cfg=None, tag='', log=print,
                   seq_init=True, lam=TC_LAM_DEFAULT, init_shifts=None):
    """【棒 2】T1 序贯预测初始化 + T2 二阶差分罚（时间一致性机制）。

    · T1 前向 pass（seq_init=True）：帧 k 初值 = 2·sp[k−1] − sp[k−2]（k=0 锚 0，
      k=1 复制 sp[0]）；维护已对齐帧和谱 al_done，帧 k 的轴扫描评分 =
      fast_score(al_done ± 候选)（参考随 pass 前进变好）；每帧一次 x/y 扫描
      （da=±init_step，无罚——序贯时 T2 的 s_{k+1} 项不完整，职责分开）。
    · rounds 精修：时刻表（st/sa/fr 冻结）与原版同构、从零起计；
      扫描用 _tc_parabola_scan（lamS>0 时带 T2 罚）。
    · 退化路径（seq_init=False 且 lam=0）由调用方走原版 p23_search，本函数不承担。
    · 【棒 3b·Task31】init_shifts (nF,2)：PA 相位层初值（K31-2：替代 T1 职责）。
      None ⇒ 全零（= 棒 2 原行为，off 路径逐位一致）。seq_init=True 时 T1 前向
      pass 从零重走轨迹、init_shifts 被覆盖（seq+PA 组合无定义面，仅 off+seq
      退化路径受支持）。
    返回 (sp, al_avg, kinfo)，接口与 p23_search 一致。"""
    nF = xf.shape[0]
    if shifter is None:
        shifter = PhaseShifterFast(cxX, cxH)

    ctf_kv = getattr(P23_mod, 'KV', DEFAULT_KV)
    ctf_cs = getattr(P23_mod, 'CS_MM', DEFAULT_CS_MM)
    ctf_amp = getattr(P23_mod, 'AMP', DEFAULT_AMP)
    ctf_bfactor = getattr(P23_mod, 'B_FACTOR', DEFAULT_B_FACTOR)
    fs, kinfo = make_scorer(kernel, xf, cxX, cxH, pixel_a, ctf_kv, ctf_cs, ctf_amp,
                            ctf_bfactor, df_init, beff_cfg=beff_cfg, tag=tag)

    if init_shifts is None:
        sp = np.zeros((nF, 2), np.float64)
    else:
        sp = np.asarray(init_shifts, np.float64).reshape(nF, 2).copy()

    # ── T1 序贯前向 pass（无罚）──
    if seq_init:
        t_seq = time.time()
        log(f" [tc·T1] sequential pass start (nF={nF}, init_step={init_step})", flush=True)
        al_done = np.zeros((cxH, cxX), np.complex64)
        da1 = [-init_step, -init_step / 3, +init_step / 3, +init_step]
        for k in range(nF):
            if k == 0:
                pred = (0.0, 0.0)
            elif k == 1:
                pred = (sp[0, 0], sp[0, 1])
            else:
                pred = (2 * sp[k - 1, 0] - sp[k - 2, 0], 2 * sp[k - 1, 1] - sp[k - 2, 1])
            sp[k] = pred
            oc = shifter.shift(xf[k], -pred[0], -pred[1])
            al_done += oc
            for axis in (0, 1):
                bd, _, oc = _pick_scan(parabola_scan_opt, parabola_scan_opt_p,
                                       da1, al_done, xf, sp, k, axis, fs,
                                       shifter, pixel_a, oc=oc,
                                       gpu_fn=parabola_scan_opt_gpu)
                ns = sp[k, axis] + bd / pixel_a
                if axis == 0:
                    nc = shifter.shift(xf[k], -ns, -sp[k, 1])
                else:
                    nc = shifter.shift(xf[k], -sp[k, 0], -ns)
                al_done = al_done - oc + nc
                sp[k, axis] = ns
                _ck('t1_frame_sp', sp[k].copy(), idx=k)   # [Task37 第四轮]
                oc = nc
        dr = np.linalg.norm(np.diff(sp, axis=0), axis=1)
        log(f" [tc·T1] sequential pass done {time.time()-t_seq:.1f}s  "
            f"sp range X=[{sp[:,0].min():.3f},{sp[:,0].max():.3f}] "
            f"Y=[{sp[:,1].min():.3f},{sp[:,1].max():.3f}]  step med={np.median(dr):.4f}px", flush=True)

    # ── T2 定标 + rounds 精修（时刻表同原版）──
    al = np.zeros((cxH, cxX), np.complex64)
    for i in range(nF):
        al += shifter.shift(xf[i], -sp[i, 0], -sp[i, 1])
    S = fs.fast_score(al / nF)
    lamS = 0.0
    if lam > 0.0:
        if S > 0.0:
            lamS = float(lam) * float(S) * float(nF)
            log(f" [tc·T2] lam={lam} S={S:.4e} lamS={lamS:.3e}", flush=True)
        else:
            log(f" [tc·T2] S<=0 守卫触发（S={S:.4e}）⇒ 罚关闭（纯 T1）", flush=True)

    st = np.full(nF, init_step)
    fr = np.zeros(nF, bool)
    sa = np.zeros(nF, int)
    pm = np.ones(nF, bool)
    for r in range(1, rounds + 1):
        tr = time.time()
        active = [k for k in range(nF) if not fr[k]]
        if r > 1:
            mv = [k for k in active if pm[k]]
            if mv:
                active = mv
        max_dx = 0.0; max_dy = 0.0
        for k in active:
            if fr[k]:
                continue
            cs = float(st[k])
            da = [-cs, -cs / 3, +cs / 3, +cs]

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdx, _, oc = _pick_scan(_tc_parabola_scan, _tc_parabola_scan_p,
                                    da, al, xf, sp, k, 0, fs, shifter, pixel_a, lamS,
                                    gpu_fn=_tc_parabola_scan_gpu)
            nsx = sp[k, 0] + bdx / pixel_a
            nc = shifter.shift(xf[k], -nsx, -oy)
            al = al - oc + nc; sp[k, 0] = nsx
            if abs(bdx) > max_dx: max_dx = abs(bdx)

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdy, _, oc = _pick_scan(_tc_parabola_scan, _tc_parabola_scan_p,
                                    da, al, xf, sp, k, 1, fs, shifter, pixel_a, lamS,
                                    gpu_fn=_tc_parabola_scan_gpu)
            nsy = sp[k, 1] + bdy / pixel_a
            nc = shifter.shift(xf[k], -ox, -nsy)
            al = al - oc + nc; sp[k, 1] = nsy
            if abs(bdy) > max_dy: max_dy = abs(bdy)

            pm[k] = bool(abs(bdx) > 1e-6 or abs(bdy) > 1e-6)
            st[k] = max(min_step, cs * 0.7)
            if st[k] <= min_step + 1e-6:
                sa[k] += 1
            if sa[k] >= 3:
                fr[k] = True
        nfz = int(fr.sum())
        curr_score = fs.fast_score(al / nF)
        d2 = sp[2:] - 2 * sp[1:-1] + sp[:-2]
        Ed2 = float((d2 ** 2).sum())
        log(f" R{r}: score={curr_score:.6e} frozen={nfz}/{nF} Ed2={Ed2:.4f} "
            f"maxD=({max_dx:.3f},{max_dy:.3f}) ({time.time()-tr:.0f}s)", flush=True)
        if nfz == nF:
            break
    if hasattr(fs, 'stats'):
        kinfo['stats'] = dict(fs.stats)
    kinfo['tc'] = dict(seq_init=bool(seq_init), lam=float(lam), S=float(S), lamS=float(lamS))
    return sp.astype(np.float32), (al / nF).astype(np.complex64), kinfo


# ═══════════════════════════════════════════════════════════════
# [Task35] GPU 扫描与搜索驱动（--device gpu 专用；cpu 路径不进入）
#
#   数学零改动：本节全部函数为 CPU 版的**逐操作镜像**——相同的算子、
#   相同的操作数顺序与 dtype 流，只是把大数组算子放到 GPU、4 候选批量
#   评估、小数组（轨迹簿记 / 抛物线拟合 / 200-bin 谱尾段）留 CPU。
#   numpy 后端下与 CPU 版逐位一致（_g1_selftest.py 本机验证）；
#   cupy 后端差异仅来自底层实现（FFT/超越函数/归约顺序），
#   由任务书判据（cc≥0.999 + ctf_cc |Δ|≤2e-4 + df 一致）在集群覆盖。
# ═══════════════════════════════════════════════════════════════
def _scan4_gpu(da, al, xfk, sp, k, axis, fs, shifter, pixel_a,
               oc=None, lamS=0.0, v=None):
    """4 候选批量扫描 = parabola_scan_opt / _tc_parabola_scan 的镜像。
    候选位移/罚项/argmax/抛物线拟合在 host 上与串行版同一公式同一 dtype；
    shift→current→fast_score 在设备上批量执行（B=len(da) 一次算完）。"""
    ox, oy = sp[k, 0], sp[k, 1]
    xp = _XPM.get_xp()
    sx = np.empty(len(da), np.float64)
    sy = np.empty(len(da), np.float64)
    for i, d in enumerate(da):
        if axis == 0:
            sx[i] = ox + d / pixel_a
            sy[i] = oy
        else:
            sx[i] = ox
            sy[i] = oy + d / pixel_a
    if oc is None:
        # [Task35·棒2·O1] oc 并入同一 shift_batch（行 0 = oc，行 1..4 = 候选）：
        # B=4+1 一次发射，省一次移位发射序列；行 0 与单帧 shift 逐操作同构 ⇒ 逐位同。
        sxs = np.concatenate(([-ox], -sx))
        sys_ = np.concatenate(([-oy], -sy))
        sh = shifter.shift_batch(xfk, sxs, sys_)          # (5,cxH,cxX)
        oc = sh[0]
        cands = sh[1:]                                    # (4,cxH,cxX) 连续视图
    else:
        cands = shifter.shift_batch(xfk, -sx, -sy)        # (4,cxH,cxX)
    # [Task35·棒2·O1] current 原地写入候选行：(al−oc)+shifted 同序逐元素
    #（先 base=al−oc，再整批加到候选行；IEEE 加法交换/结合由同序保证 ⇒ 逐位同）
    base = al - oc
    xp.add(base, cands, out=cands)
    for _ci in range(len(da)):
        _ck('scan_current', cands[_ci], idx=_ci)   # [Task37 第四轮·临时]
    y = np.asarray(fs.fast_score_batch(cands), dtype=np.float64)
    if lamS > 0.0:
        for i in range(len(da)):
            cand = sx[i] if axis == 0 else sy[i]
            y[i] = y[i] - lamS * _tc_d2_three(v.copy(), k, cand)
    x = np.array(da, dtype=float)
    idx = np.argmax(y)
    if idx == 0:
        x_fit, y_fit = x[:3], y[:3]
    elif idx == 3:
        x_fit, y_fit = x[1:], y[1:]
    else:
        x_fit, y_fit = x[idx - 1:idx + 2], y[idx - 1:idx + 2]
    M = np.vstack([x_fit ** 2, x_fit, np.ones_like(x_fit)]).T
    a, b, c = np.linalg.lstsq(M, y_fit, rcond=None)[0]
    _ck('scan_y', y)   # [Task37 第四轮]（罚后，与 cpu _tc 版同语义）
    if a < 0:
        vertex_x = -b / (2 * a)
        if vertex_x < da[0]: vertex_x = da[0]
        if vertex_x > da[-1]: vertex_x = da[-1]
        _ck('scan_ret', y[idx])   # [Task37 第四轮]
        return vertex_x, y[idx], oc
    _ck('scan_ret', y[idx])   # [Task37 第四轮]
    return da[idx], y[idx], oc


def parabola_scan_opt_gpu(da, al, xf, sp, k, axis, fs, shifter, pixel_a, oc=None):
    """parabola_scan_opt 的 GPU 批量镜像（xf 为设备栈）。"""
    return _scan4_gpu(da, al, xf[k], sp, k, axis, fs, shifter, pixel_a, oc=oc)


def _tc_parabola_scan_gpu(da, al, xf, sp, k, axis, fs, shifter, pixel_a, lamS):
    """_tc_parabola_scan 的 GPU 批量镜像（含 T2 二阶差分罚，罚项 host 计算）。"""
    v = sp[:, axis].astype(np.float64) if lamS > 0.0 else None
    return _scan4_gpu(da, al, xf[k], sp, k, axis, fs, shifter, pixel_a,
                      oc=None, lamS=lamS, v=v)


def p23_search_gpu(xf, cxX, cxH, rounds=8, pixel_a=1.040, shifter=None,
                   init_step=DEFAULT_INIT_STEP, min_step=DEFAULT_MIN_STEP, verbose=False,
                   score_mode='current', kernel='template', df_init='auto', beff_cfg=None,
                   inherit_dfs=None, tag='', init_shifts=None, active_frames=None,
                   bfactor_override=None, xf_host=None):
    """p23_search 的 GPU 镜像（--device gpu 专用）。
    轮次/候选时刻表/冻结逻辑与 p23_search 逐行同构；差异仅执行设备：
      · xf / al / shifted / current 在 GPU；4 候选批量（_scan4_gpu）；
      · 评分核 = GpuFastCTFScorer（径向 bincount 上卡，200-bin 尾段 CPU）；
      · make_scorer（df 初值）在 host 上用 xf_host 计算 —— 与 CPU 版同源同输入。
    xf_host 为 None 时按 asnumpy(xf) 取。"""
    if shifter is None:
        shifter = _XPM.GpuPhaseShifter(cxX, cxH)
    if xf_host is None:
        xf_host = _XPM.asnumpy(xf)

    ctf_kv = getattr(P23_mod, 'KV', DEFAULT_KV)
    ctf_cs = getattr(P23_mod, 'CS_MM', DEFAULT_CS_MM)
    ctf_amp = getattr(P23_mod, 'AMP', DEFAULT_AMP)
    ctf_bfactor = getattr(P23_mod, 'B_FACTOR', DEFAULT_B_FACTOR)
    if bfactor_override is not None:
        ctf_bfactor = float(bfactor_override)

    nF = xf.shape[0]
    fs, kinfo = make_scorer(kernel, xf_host, cxX, cxH, pixel_a, ctf_kv, ctf_cs, ctf_amp,
                            ctf_bfactor, df_init, beff_cfg=beff_cfg,
                            inherit_dfs=inherit_dfs, tag=tag)

    if init_shifts is None:
        sp = np.zeros((nF, 2), np.float64)
    else:
        sp = np.asarray(init_shifts, np.float64).reshape(nF, 2).copy()
    st = np.full(nF, init_step)
    fr = np.zeros(nF, bool); sa = np.zeros(nF, int); pm = np.ones(nF, bool)
    if active_frames is not None:
        af = np.asarray(active_frames, bool).reshape(nF)
        fr = ~af
    al = _XPM.get_xp().zeros((cxH, cxX), np.complex64)

    # [Task35·棒2·O2] al 全程驻留显存：初始化移位一次批量发射，累加仍按帧序
    # `al +=` 逐行（与原循环同一加法顺序 ⇒ 逐位同；行值与单帧 shift 逐位同）
    if init_shifts is None:
        shifted0 = shifter.shift_batch(xf, np.zeros(nF), np.zeros(nF))
    else:
        shifted0 = shifter.shift_batch(xf, -sp[:, 0], -sp[:, 1])
    for i in range(nF):
        al += shifted0[i]

    if verbose:
        print(f"    [P23_Search·gpu] CTF Params: KV={ctf_kv}kV, Cs={ctf_cs}mm, Amp={ctf_amp}, B={ctf_bfactor}", flush=True)
        print(f"    [P23_Search·gpu] Search Params: InitStep={init_step}, MinStep={min_step}", flush=True)

    for r in range(1, rounds + 1):
        tr = time.time()
        active = [k for k in range(nF) if not fr[k]]
        if r > 1:
            mv = [k for k in active if pm[k]]
            if mv: active = mv

        max_dx = 0.0; max_dy = 0.0
        _xp_g = _XPM.get_xp()

        for k in active:
            if fr[k]: continue
            cs = float(st[k])
            da = [-cs, -cs / 3, +cs / 3, +cs]

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdx, _, oc = _pick_scan(parabola_scan_opt, parabola_scan_opt_p,
                                    da, al, xf, sp, k, 0, fs, shifter, pixel_a,
                                    gpu_fn=parabola_scan_opt_gpu)
            nsx = sp[k, 0] + bdx / pixel_a
            nc = shifter.shift(xf[k], -nsx, -oy)
            # [Task35·棒2·O2] al 原地更新（(al−oc)+nc 同序逐元素 ⇒ 逐位同）
            _xp_g.subtract(al, oc, out=al); _xp_g.add(al, nc, out=al)
            sp[k, 0] = nsx
            if abs(bdx) > max_dx: max_dx = abs(bdx)

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdy, _, oc = _pick_scan(parabola_scan_opt, parabola_scan_opt_p,
                                    da, al, xf, sp, k, 1, fs, shifter, pixel_a,
                                    gpu_fn=parabola_scan_opt_gpu)
            nsy = sp[k, 1] + bdy / pixel_a
            nc = shifter.shift(xf[k], -ox, -nsy)
            _xp_g.subtract(al, oc, out=al); _xp_g.add(al, nc, out=al)
            sp[k, 1] = nsy
            if abs(bdy) > max_dy: max_dy = abs(bdy)

            pm[k] = bool(abs(bdx) > 1e-6 or abs(bdy) > 1e-6)
            st[k] = max(min_step, cs * 0.7)
            if st[k] <= min_step + 1e-6: sa[k] += 1
            if sa[k] >= 3: fr[k] = True

        nfz = int(fr.sum())
        curr_score = fs.fast_score(al / nF)

        if verbose:
            rms_shift = np.sqrt(np.mean(sp ** 2))
            print(f"    [R{r}] Score={curr_score:.6e} | Active={len(active)}/{nF} | Frozen={nfz}/{nF} | RMS_Shift={rms_shift:.3f}px | Max_Delta=({max_dx:.3f},{max_dy:.3f}) | Time={time.time()-tr:.1f}s", flush=True)
        else:
            print(f" R{r}: score={curr_score:.6e} frozen={nfz}/{nF} ({time.time()-tr:.0f}s)", flush=True)

        if nfz == nF: break
    if hasattr(fs, 'stats'):
        kinfo['stats'] = dict(fs.stats)
    return sp.astype(np.float32), _XPM.asnumpy(al / nF).astype(np.complex64), kinfo


def p23_search_seq_gpu(xf, cxX, cxH, rounds=8, pixel_a=1.040, shifter=None,
                       init_step=DEFAULT_INIT_STEP, min_step=DEFAULT_MIN_STEP,
                       kernel='template', df_init='auto', beff_cfg=None, tag='', log=print,
                       seq_init=True, lam=TC_LAM_DEFAULT, init_shifts=None, xf_host=None):
    """p23_search_seq 的 GPU 镜像（--device gpu 专用；T1/T2 时刻表逐行同构）。
    xf = 设备栈；xf_host = 同一数据 host 副本（df 初值/评分核预计算用）。"""
    if shifter is None:
        shifter = _XPM.GpuPhaseShifter(cxX, cxH)
    if xf_host is None:
        xf_host = _XPM.asnumpy(xf)

    ctf_kv = getattr(P23_mod, 'KV', DEFAULT_KV)
    ctf_cs = getattr(P23_mod, 'CS_MM', DEFAULT_CS_MM)
    ctf_amp = getattr(P23_mod, 'AMP', DEFAULT_AMP)
    ctf_bfactor = getattr(P23_mod, 'B_FACTOR', DEFAULT_B_FACTOR)
    fs, kinfo = make_scorer(kernel, xf_host, cxX, cxH, pixel_a, ctf_kv, ctf_cs, ctf_amp,
                            ctf_bfactor, df_init, beff_cfg=beff_cfg, tag=tag)

    if init_shifts is None:
        sp = np.zeros((xf.shape[0], 2), np.float64)
    else:
        sp = np.asarray(init_shifts, np.float64).reshape(xf.shape[0], 2).copy()
    nF = xf.shape[0]

    # ── T1 序贯前向 pass（无罚）──
    if seq_init:
        t_seq = time.time()
        log(f" [tc·T1·gpu] sequential pass start (nF={nF}, init_step={init_step})", flush=True)
        al_done = _XPM.get_xp().zeros((cxH, cxX), np.complex64)
        _xp_t1 = _XPM.get_xp()
        da1 = [-init_step, -init_step / 3, +init_step / 3, +init_step]
        for k in range(nF):
            if k == 0:
                pred = (0.0, 0.0)
            elif k == 1:
                pred = (sp[0, 0], sp[0, 1])
            else:
                pred = (2 * sp[k - 1, 0] - sp[k - 2, 0], 2 * sp[k - 1, 1] - sp[k - 2, 1])
            sp[k] = pred
            oc = shifter.shift(xf[k], -pred[0], -pred[1])
            al_done += oc
            for axis in (0, 1):
                bd, _, oc = _pick_scan(parabola_scan_opt, parabola_scan_opt_p,
                                       da1, al_done, xf, sp, k, axis, fs,
                                       shifter, pixel_a, oc=oc,
                                       gpu_fn=parabola_scan_opt_gpu)
                ns = sp[k, axis] + bd / pixel_a
                if axis == 0:
                    nc = shifter.shift(xf[k], -ns, -sp[k, 1])
                else:
                    nc = shifter.shift(xf[k], -sp[k, 0], -ns)
                # [Task35·棒2·O2] al_done 原地更新（(al_done−oc)+nc 同序 ⇒ 逐位同）
                _xp_t1.subtract(al_done, oc, out=al_done)
                _xp_t1.add(al_done, nc, out=al_done)
                sp[k, axis] = ns
                _ck('t1_frame_sp', sp[k].copy(), idx=k)   # [Task37 第四轮]
                oc = nc
        dr = np.linalg.norm(np.diff(sp, axis=0), axis=1)
        log(f" [tc·T1·gpu] sequential pass done {time.time()-t_seq:.1f}s  "
            f"sp range X=[{sp[:,0].min():.3f},{sp[:,0].max():.3f}] "
            f"Y=[{sp[:,1].min():.3f},{sp[:,1].max():.3f}]  step med={np.median(dr):.4f}px", flush=True)

    # ── T2 定标 + rounds 精修（时刻表同原版）──
    al = _XPM.get_xp().zeros((cxH, cxX), np.complex64)
    # [Task35·棒2·O2] 初始化移位一次批量发射，累加按帧序逐行（逐位同）
    shifted0 = shifter.shift_batch(xf, -sp[:, 0], -sp[:, 1])
    for i in range(nF):
        al += shifted0[i]
    S = fs.fast_score(al / nF)
    lamS = 0.0
    if lam > 0.0:
        if S > 0.0:
            lamS = float(lam) * float(S) * float(nF)
            log(f" [tc·T2·gpu] lam={lam} S={S:.4e} lamS={lamS:.3e}", flush=True)
        else:
            log(f" [tc·T2·gpu] S<=0 守卫触发（S={S:.4e}）⇒ 罚关闭（纯 T1）", flush=True)

    st = np.full(nF, init_step)
    fr = np.zeros(nF, bool)
    sa = np.zeros(nF, int)
    pm = np.ones(nF, bool)
    for r in range(1, rounds + 1):
        tr = time.time()
        active = [k for k in range(nF) if not fr[k]]
        if r > 1:
            mv = [k for k in active if pm[k]]
            if mv:
                active = mv
        max_dx = 0.0; max_dy = 0.0
        _xp_g = _XPM.get_xp()
        for k in active:
            if fr[k]:
                continue
            cs = float(st[k])
            da = [-cs, -cs / 3, +cs / 3, +cs]

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdx, _, oc = _pick_scan(_tc_parabola_scan, _tc_parabola_scan_p,
                                    da, al, xf, sp, k, 0, fs, shifter, pixel_a, lamS,
                                    gpu_fn=_tc_parabola_scan_gpu)
            nsx = sp[k, 0] + bdx / pixel_a
            nc = shifter.shift(xf[k], -nsx, -oy)
            # [Task35·棒2·O2] al 原地更新（(al−oc)+nc 同序逐元素 ⇒ 逐位同）
            _xp_g.subtract(al, oc, out=al); _xp_g.add(al, nc, out=al)
            sp[k, 0] = nsx
            if abs(bdx) > max_dx: max_dx = abs(bdx)

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdy, _, oc = _pick_scan(_tc_parabola_scan, _tc_parabola_scan_p,
                                    da, al, xf, sp, k, 1, fs, shifter, pixel_a, lamS,
                                    gpu_fn=_tc_parabola_scan_gpu)
            nsy = sp[k, 1] + bdy / pixel_a
            nc = shifter.shift(xf[k], -ox, -nsy)
            _xp_g.subtract(al, oc, out=al); _xp_g.add(al, nc, out=al)
            sp[k, 1] = nsy
            if abs(bdy) > max_dy: max_dy = abs(bdy)

            pm[k] = bool(abs(bdx) > 1e-6 or abs(bdy) > 1e-6)
            st[k] = max(min_step, cs * 0.7)
            if st[k] <= min_step + 1e-6:
                sa[k] += 1
            if sa[k] >= 3:
                fr[k] = True
        nfz = int(fr.sum())
        curr_score = fs.fast_score(al / nF)
        d2 = sp[2:] - 2 * sp[1:-1] + sp[:-2]
        Ed2 = float((d2 ** 2).sum())
        log(f" R{r}: score={curr_score:.6e} frozen={nfz}/{nF} Ed2={Ed2:.4f} "
            f"maxD=({max_dx:.3f},{max_dy:.3f}) ({time.time()-tr:.0f}s)", flush=True)
        if nfz == nF:
            break
    if hasattr(fs, 'stats'):
        kinfo['stats'] = dict(fs.stats)
    kinfo['tc'] = dict(seq_init=bool(seq_init), lam=float(lam), S=float(S), lamS=float(lamS))
    return sp.astype(np.float32), _XPM.asnumpy(al / nF).astype(np.complex64), kinfo


# ═══════════════════════════════════════════════════════════════
# fuse_and_average（固定实现）
# ═══════════════════════════════════════════════════════════════
def fuse_and_average(frames_gc, starts, pat_shifts, centers, psX, psY, xW, cxH, verbose=False):
    nF = len(frames_gc); nPatches = len(starts)
    output = np.zeros((cxH, xW), np.float64)
    xx = np.arange(xW, dtype=np.float32); yy = np.arange(cxH, dtype=np.float32)[:, None]
    weight_maps = np.zeros((nPatches, cxH, xW), np.float32)
    for pi in range(nPatches):
        cx, cy = centers[pi]
        dx = (xx - cx) / xW; dy = (yy - cy) / cxH
        dist = np.sqrt(dx * dx + dy * dy)
        weight_maps[pi] = np.where(dist < 0.6, np.exp(-100 * dist), 0.0).astype(np.float32)
    w_sum = weight_maps.sum(axis=0)
    xx_idx = np.arange(xW, dtype=np.float32); yy_idx = np.arange(cxH, dtype=np.float32)
    for f in range(nF):
        sx = np.einsum('i,ijk->jk', pat_shifts[f, :, 0].astype(np.float64), weight_maps)
        sy = np.einsum('i,ijk->jk', pat_shifts[f, :, 1].astype(np.float64), weight_maps)
        mx = np.divide(sx, w_sum, out=np.zeros_like(sx), where=w_sum > 0)
        my = np.divide(sy, w_sum, out=np.zeros_like(sy), where=w_sum > 0)
        src_x = np.round(xx_idx[None, :] - mx).astype(np.int32)
        src_y = np.round(yy_idx[:, None] - my).astype(np.int32)
        src_x = np.clip(src_x, 0, xW - 1); src_y = np.clip(src_y, 0, cxH - 1)
        output += frames_gc[f, src_y, src_x]
        if verbose and (f + 1) % 5 == 0:
            print(f"      [Fusion] Frame {f+1}/{nF} processed", flush=True)
        elif (f + 1) % 20 == 0:
            print(f" Frame {f+1}/{nF}", flush=True)
    return (output / nF).astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# [Task34] fusion 帧级线程并行变体（workers>1 时被调用，逐位一致）
#   每帧贡献（位移加权求 mx/my -> gather）互不依赖；主线程按帧序
#   `output += contrib`，加法顺序与串行版一致 ⇒ 输出逐位一致。
# ═══════════════════════════════════════════════════════════════
def _fuse_frame_contrib(f, frames_gc, pat_shifts, weight_maps, w_sum,
                        xx_idx, yy_idx, xW, cxH):
    sx = np.einsum('i,ijk->jk', pat_shifts[f, :, 0].astype(np.float64), weight_maps)
    sy = np.einsum('i,ijk->jk', pat_shifts[f, :, 1].astype(np.float64), weight_maps)
    mx = np.divide(sx, w_sum, out=np.zeros_like(sx), where=w_sum > 0)
    my = np.divide(sy, w_sum, out=np.zeros_like(sy), where=w_sum > 0)
    src_x = np.round(xx_idx[None, :] - mx).astype(np.int32)
    src_y = np.round(yy_idx[:, None] - my).astype(np.int32)
    src_x = np.clip(src_x, 0, xW - 1); src_y = np.clip(src_y, 0, cxH - 1)
    return frames_gc[f, src_y, src_x]


def fuse_and_average_p(frames_gc, starts, pat_shifts, centers, psX, psY, xW, cxH,
                       exec_, verbose=False):
    nF = len(frames_gc); nPatches = len(starts)
    output = np.zeros((cxH, xW), np.float64)
    xx = np.arange(xW, dtype=np.float32); yy = np.arange(cxH, dtype=np.float32)[:, None]
    weight_maps = np.zeros((nPatches, cxH, xW), np.float32)
    for pi in range(nPatches):
        cx, cy = centers[pi]
        dx = (xx - cx) / xW; dy = (yy - cy) / cxH
        dist = np.sqrt(dx * dx + dy * dy)
        weight_maps[pi] = np.where(dist < 0.6, np.exp(-100 * dist), 0.0).astype(np.float32)
    w_sum = weight_maps.sum(axis=0)
    xx_idx = np.arange(xW, dtype=np.float32); yy_idx = np.arange(cxH, dtype=np.float32)
    contribs = list(exec_.map(
        lambda f: _fuse_frame_contrib(f, frames_gc, pat_shifts, weight_maps, w_sum,
                                      xx_idx, yy_idx, xW, cxH), range(nF)))
    for f in range(nF):
        output += contribs[f]
    return (output / nF).astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# [Task34] patch 搜索任务（workers>1 时的 spawn 子进程入口；逐位一致）
#   patch 间无依赖；每任务自带 patch 数据副本，内部与串行版同一函数路径。
# ═══════════════════════════════════════════════════════════════
def _ck_child_disable():
    """[Task37·五轮] 子进程内关闭探针（JSONL 单写者纪律）：
    · spawn（Windows）子进程 `_CK_FH` 为 None ⇒ 写入会 AttributeError（探针把并行
      作业打断，实测于 P23_DEBUG_CK=1 + --workers>1）；
    · fork（Linux 集群）子进程会继承同一文件句柄 ⇒ 多写者交错污染行序。
    两者都靠「任务入口一键关探针」消除；探针行由主进程单点发射（patch_result 已在
    父进程发出），故两侧臂仍严格对齐。"""
    global _CK
    _CK = False


def _patch_search_task(a):
    _ck_child_disable()      # [Task37·五轮] 子进程不写探针
    (pi, patch_arr, p_cmpY, p_cmpX, p_rounds, pixel_a, init_step, min_step, verbose,
     kernel_patch, df_init, beff_cfg, inherit_dfs, use_m4_anchored, m4_anchor_mu,
     uid) = a
    shifter = PhaseShifterFast(p_cmpX, p_cmpY)
    if use_m4_anchored:
        sp_prior_p, _ = p23_patch_search(
            patch_arr, p_cmpY, p_cmpX, rounds=p_rounds, pixel_a=pixel_a,
            shifter=shifter, init_step=init_step, min_step=min_step,
            verbose=verbose, kernel='template', df_init=df_init,
            beff_cfg=beff_cfg, tag=f'{uid}:priorP{pi}')
        sp, kinfo_p = p23_patch_search_anchored(
            patch_arr, p_cmpY, p_cmpX, rounds=p_rounds, pixel_a=pixel_a,
            shifter=shifter, init_step=init_step, min_step=min_step,
            kernel='m4', df_init=df_init, beff_cfg=beff_cfg,
            inherit_dfs=inherit_dfs, prior=sp_prior_p, mu=m4_anchor_mu,
            tag=f'{uid}:patch{pi}')
    else:
        sp, kinfo_p = p23_patch_search(
            patch_arr, p_cmpY, p_cmpX, rounds=p_rounds, pixel_a=pixel_a,
            shifter=shifter, init_step=init_step, min_step=min_step,
            verbose=verbose, kernel=kernel_patch, df_init=df_init,
            beff_cfg=beff_cfg, inherit_dfs=inherit_dfs, tag=f'{uid}:patch{pi}')
    return pi, sp, dict(kinfo_p.get('stats', {})), kinfo_p.get('dfs')


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('uid'); p.add_argument('s1_npy'); p.add_argument('output_dir')
    p.add_argument('--g-rounds', type=int, default=8)
    p.add_argument('--p-rounds', type=int, default=6)
    p.add_argument('--pixel-size', type=float, default=0.26)
    p.add_argument('--full-group-n', type=int, default=1)
    p.add_argument('--patch-group-n', type=int, default=2)
    p.add_argument('--fft-workers', type=int, default=-1)
    p.add_argument('--score-mode', type=str, default='current', choices=['current', 'bg_sub', 'log', 'corr'])
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--kv', type=float, default=None)
    p.add_argument('--cs-mm', type=float, default=None)
    p.add_argument('--amp', type=float, default=None)
    p.add_argument('--b-factor', type=float, default=None)
    p.add_argument('--init-step', type=float, default=None)
    p.add_argument('--min-step', type=float, default=None)
    p.add_argument('--search-pixel-size', type=float, default=None)
    p.add_argument('--smooth-weight', type=float, default=0.5)
    # ── 棒 1：全帧离群帧检测 + 2×B 重对齐（默认 0 = 起点逐位行为）──
    p.add_argument('--outlier-realign', type=int, default=0, choices=[0, 1])
    p.add_argument('--no-intermediates', action='store_true')
    p.add_argument('--patch-grid', type=int, nargs=2, default=[5, 5], metavar=('NX', 'NY'))
    # ── 棒 4：patch 尺寸规则（按输出像素定 patch 大小，替代固定 5x5 等分；默认 0 = 起点逐位行为）──
    p.add_argument('--patch-size-rule', type=int, default=0, choices=[0, 1])
    p.add_argument('--output-bin', type=int, default=1)
    # ── 棒 4：评分核开关 ──
    p.add_argument('--kernel-global', type=str, default='template', choices=['template', 'beff'])
    p.add_argument('--kernel-patch', type=str, default='template', choices=['template', 'beff'])
    p.add_argument('--df-init', type=str, default='auto', choices=['auto', 'scan'])
    p.add_argument('--beff-nbins', type=int, default=BEFF_DEF['nbins'])
    p.add_argument('--beff-bin-mode', type=str, default=BEFF_DEF['bin_mode'], choices=['k', 'k2'])
    p.add_argument('--beff-nsec', type=int, default=BEFF_DEF['nsec'])
    p.add_argument('--beff-n-period', type=float, default=BEFF_DEF['n_period'])
    p.add_argument('--beff-step-frac', type=float, default=BEFF_DEF['step_frac'])
    p.add_argument('--beff-zmin', type=float, default=BEFF_DEF['z_min'])
    p.add_argument('--beff-guard', type=str, default=BEFF_DEF['guard'], choices=['raw', 'bad', 'clip'])
    p.add_argument('--beff-guard-val', type=float, default=BEFF_DEF['guard_val'])
    p.add_argument('--beff-band-lo', type=float, default=BC.K_LO_DEF)
    p.add_argument('--beff-band-hi', type=float, default=BC.K_HI_DEF)
    # ── Task16 棒 1：能量核开关（默认 off = 与 v08 起点逐位一致）──
    # 棒 3 起：m4 = 先验锚定精修（template 初轨迹 + 位移先验正则，见 p23_search_anchored 注释）
    p.add_argument('--kernel-energy', type=str, default='off', choices=['off', 'm4'])
    p.add_argument('--m4-anchor-mu', type=float, default=M4_ANCHOR_MU_DEFAULT,
                   help='m4 先验锚定的偏离惩罚系数 μ（全局统一，预注册冻结）')
    # ── 棒 2：轨迹时间一致性（T1 序贯初始化 + T2 二阶差分罚；预注册冻结）──
    # 【棒 3b·Task31（K31-2）】默认从 'seq' 改 'indep'：T1 序贯预测初始化在 200 档
    #   噪声下单环节即误差累积爆炸（棒 3a V1 消减 97.3–98.7%），其职责（全帧搜索
    #   初值）由 PA 相位层接管；off+seq 组合保留 = 与 v10 逐位一致的退化路径。
    p.add_argument('--tc-init', type=str, default='indep', choices=['indep', 'seq'],
                   help='T1 序贯预测初始化（seq=开，治大漂移；indep=独立逐帧=原版行为；'
                        'v31 默认 indep——T1 职责由 --phase-layer pa 接管）')
    p.add_argument('--tc-lam', type=float, default=TC_LAM_DEFAULT,
                   help='T2 二阶差分罚强度 λ（0=关；预注册候选 {0.3,1.0,3.0}，默认 1.0）')
    # ── 棒 3b（Task31）：PA 相位层接线（裁定 K31-2）──
    #   pa（默认）：全帧搜索前跑 PhaseAligner（adj+ref 双链、链级门控/降级，
    #     逻辑原样来自棒 2.6），其 WLS 轨迹作全帧搜索 init_shifts（替代 T1 职责）；
    #     两链皆失效（Q_med<Q_FLOOR）⇒ 初值回退全零（= 零初值全搜，V6 已证安全底）。
    #   off：不跑 PA、初值全零——off+seq ⇒ 代码路径与 v10 逐位一致（退化一致性硬闸）。
    p.add_argument('--phase-layer', type=str, default='pa', choices=['pa', 'off'],
                   help='PA 相位层（pa=开，PhaseAligner 初值替代 T1 职责；off=关）')
    # ── [Task34] 多进程/多线程开关（默认 1 = 全部原串行路径，逐位不变）──
    p.add_argument('--workers', type=int, default=1,
                   help='[Task34] >1 = 候选级线程并行（全帧搜索，逐位一致）+ '
                        'patch 级进程并行 + fusion 帧级线程并行；默认 1 = 串行')
    # ── [Task35] GPU 后端开关（默认 cpu = Task34 路径逐位不变）──
    p.add_argument('--device', default='cpu', choices=['cpu', 'gpu'],
                   help='[Task35/Task37·五轮] 执行设备：gpu = CuPy 后端，**phase3 重建** + '
                        '可选 phase2 实验档（见 --gpu-xcf/--gpu-pa/--gpu-scan）；'
                        '默认 phase2 决策链全 host（与 cpu 逐位同源，判据 cc≥0.999 取 1.0）。'
                        '仅支持 template 核 + kernel-energy off；cpu = 默认路径（逐位基线）')
    # ── [Task37·第五轮] 决策链分层 host 化开关（默认 host = 逐位同源；gpu = 实验/性能档）──
    #   背景：CPU/GPU 分歧的根因是 phase2 的**离散决策**（argmax/窗搜索/候选选择）
    #   对 cuFFT/超越函数/bincount 归约序的 ulp 级差敏感（首分歧点 xf_built）。
    #   故 device=gpu 时把「参与决策的数值链」逐级钉回 host（numpy/scipy，与 CPU
    #   逐位同源），GPU 只保留无离散决策的批量数值（phase3）。下列开关用于
    #   性能/诊断实验：置 gpu 即恢复对应层的设备实现，**非逐位**，不可用于验收。
    p.add_argument('--gpu-xcf', default='host', choices=['host', 'gpu'],
                   help='[Task37·五轮] XCF 谱栈（Step0 rfft2+FourierCrop）构建后端：'
                        'host=scipy.fft（默认，与 cpu 逐位同源）；gpu=cuFFT（实验，首分歧点）')
    p.add_argument('--gpu-pa', default='host', choices=['host', 'gpu'],
                   help='[Task37·五轮] PA 相位层后端：host=PhaseAligner（默认，逐位同源）；'
                        'gpu=PhaseAlignerGPU（实验）')
    p.add_argument('--gpu-scan', default='host', choices=['host', 'gpu'],
                   help='[Task37·五轮] 全帧搜索扫描后端：host=host 串行/线程并行（默认，逐位同源）；'
                        'gpu=4 候选批量 cuFFT 扫描（实验；sp_global 有 ~1e-6px 差，'
                        '经 gc 传入 patch 有翻选风险，不可用于验收）')
    # ── [Task36] 轨迹输出（对标 mc3 OutAln；默认关 = 不写任何文件）──
    p.add_argument('--trajectory', action='store_true',
                   help='[Task36] 输出 <uid>_trajectory.txt（每帧 frame dx dy，'
                        'Å = XCF-px 位移 × xcf_px = raw_px × xb；默认关 = 不写）')
    p.add_argument('--aln-mc3', action='store_true',
                   help='[Task36] 输出 <uid>_aln.aln（mc3 OutAln 兼容文本：首行帧数，'
                        '其后每行 帧号 dx dy，raw-frame px、相对首帧；默认关 = 不写）')
    args = p.parse_args()

    global _SCAN_EXEC, _P2_POOL_WORKERS
    # [Task37·五轮] --workers 统一 = 本机 host 并行度：phase2 决策链 host 化后，
    # gpu 档的 phase2 与 cpu 档同实现，故同一并行设施（候选线程/patch 进程/fusion
    # 线程）对两档都适用（Task34 已证 workers>1 与 workers=1 逐位一致）。
    # phase3 的 --workers 语义由 p23_refine 自决（gpu=帧上卡批、cpu=帧级进程池）。
    if args.workers > 1:
        _SCAN_EXEC = _thread_pool(args.workers)

    use_m4_anchored = (args.kernel_energy == 'm4')

    # [Task37·五轮] 分层后端解析：device=gpu 下三层默认全 host（逐位同源），
    # gpu 档仅作性能/诊断实验（--gpu-xcf/--gpu-pa/--gpu-scan gpu）。
    gpu_dev = (args.device == 'gpu')
    gpu_xcf = gpu_dev and args.gpu_xcf == 'gpu'
    gpu_pa = gpu_dev and args.gpu_pa == 'gpu'
    gpu_scan = gpu_dev and args.gpu_scan == 'gpu'
    # [Task37·五轮] 设备态=gpu 但本运行要求 host 扫描 ⇒ 挂起 _pick_scan 的 gpu 分派
    # （同一作用域开关，patch 段会临时再置位；段尾恢复到此处定下的值）。
    _host_scan_flag = gpu_dev and not gpu_scan
    if gpu_dev:
        _XPM.set_force_host_scan(_host_scan_flag)
        # [Task37·五轮] 评分核同源：host 扫描 ⇒ host 评分核（否则 host 搜索会用
        # GPU 打分，bincount 原子序差直接进候选比较 ⇒ 翻选）。
        set_host_scorer(_host_scan_flag)

    if args.device == 'gpu':
        # [Task35] 移植面守卫：beff 评分核未移植（留 CPU），拒绝静默换道。
        # [Task37·五轮] m4 在 gpu 档同样放行：prior 生成层后端跟随 --gpu-scan
        # （默认 host），m4 锚定精修恒在 host（numpy，语义冻结）。
        if args.kernel_global != 'template' or args.kernel_patch != 'template':
            raise SystemExit('[p23_align] --device gpu 仅支持 --kernel-global/--kernel-patch '
                             'template（beff 核未移植，留 CPU）')
        _XPM.set_device('gpu')
        print(f" [Task37·五轮] 分层后端: xcf={args.gpu_xcf} pa={args.gpu_pa} "
              f"scan={args.gpu_scan}  gc=host patch=host fusion=host  "
              f"phase3=gpu(workers={args.workers})", flush=True)

    if args.kv is not None: P23_mod.KV = args.kv
    if args.cs_mm is not None: P23_mod.CS_MM = args.cs_mm
    if args.amp is not None: P23_mod.AMP = args.amp
    if args.b_factor is not None: P23_mod.B_FACTOR = args.b_factor

    beff_cfg = dict(nbins=args.beff_nbins, bin_mode=args.beff_bin_mode, nsec=args.beff_nsec,
                    n_period=args.beff_n_period, step_frac=args.beff_step_frac,
                    z_min=args.beff_zmin, guard=args.beff_guard,
                    guard_val=args.beff_guard_val,
                    band=(args.beff_band_lo, args.beff_band_hi))

    init_step = args.init_step if args.init_step is not None else DEFAULT_INIT_STEP
    min_step = args.min_step if args.min_step is not None else DEFAULT_MIN_STEP

    uid = args.uid; out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)
    _ck_init(out_dir, args.device)   # [Task37 第四轮] 探针初始化（默认关闭）
    vdir = os.path.join(out_dir, 'verbose') if args.verbose else None
    if vdir: os.makedirs(vdir, exist_ok=True)

    t0 = time.time(); tr = TransformRecorder()
    print(f"[Phase2-fast-棒4] {uid}  kernel=G:{args.kernel_global}/P:{args.kernel_patch} "
          f"df-init={args.df_init}"
          + (f" + m4-anchored(mu={args.m4_anchor_mu})" if use_m4_anchored else ""),
          flush=True)

    raw_px = float(args.pixel_size)
    src = np.load(args.s1_npy, mmap_mode='r')
    nF, H, W = src.shape
    _ck_file('s1_file', args.s1_npy)   # [Task37 第四轮]
    print(f" Frames: {nF}x{H}x{W} dtype={src.dtype} pixel={raw_px:.3f}A", flush=True)
    assert raw_px > 0.01 and raw_px < 100.0

    # ═══ Step 0: bin2 + XCF 构建合并成一趟（mmap 逐帧）═══
    bin2_H, bin2_W = H // 2, W // 2
    if args.search_pixel_size is not None:
        target_px = float(args.search_pixel_size)
        target_xb = target_px / raw_px
        cxH = int(H / target_xb + 0.5) // 2 * 2
        xW = int(W / target_xb + 0.5)
        cxX = xW // 2 + 1
        xb = float(W // 2 + 1 - 1.0) / float(cxX - 1.0) if cxX > 1 else 1.0
        xb = max(xb, float(H) / float(cxH))
        xcf_px = raw_px * xb
        xcf_src = f'fixed={target_px}A/pix'
    else:
        (cxH, xW), (cxH2, cxX), xb = xcf_dims(W, H)
        xcf_px = raw_px * xb
        xcf_src = 'auto'

    print(f" XCF: {cxH}x{cxX}(cmp) real={xW} xb={xb:.4f} xcf_px={xcf_px:.3f}A ({xcf_src})", flush=True)
    tr.record('xcf_crop', [bin2_H, bin2_W], [cxH, cxX], pixel_size=[raw_px * 2, xcf_px], note=f'FourierCrop to XCF ({xcf_src})')

    t_b2 = time.time()
    norm_bin2 = float(bin2_H * bin2_W)
    xf_dev = None
    if gpu_xcf:
        # [Task37·五轮] 实验档：cuFFT 构建（首分歧点，仅性能/诊断用）。
        xf_dev = _XPM.build_xcf_stack(src, nF, H, W, cxH, cxX, norm_bin2,
                                      fft_workers=args.fft_workers,
                                      batch=max(1, args.workers))
        xf = _XPM.asnumpy(xf_dev)
        _XPM.free_mempool()
    else:
        # [Task37·五轮] 默认（cpu 档 + gpu 档）：host scipy.fft 构建，与 CPU 路径
        # **同一段代码**逐位同源 —— 这是「xf_built 首分歧」的直接消除点。
        xf = np.zeros((nF, cxH, cxX), np.complex64)
        for i in range(nF):
            _fr = np.asarray(src[i], dtype=np.float32)
            fbi = (_fr[::2, ::2] + _fr[1::2, ::2] + _fr[::2, 1::2] + _fr[1::2, 1::2]) * np.float32(0.25)
            ff = fft_rfft2(fbi, workers=args.fft_workers) / norm_bin2
            r = np.zeros((cxH, cxX), np.complex64)
            cH = min(cxH // 2, ff.shape[0] // 2); cX = min(cxX, ff.shape[1])
            r[:cH, :cX] = ff[:cH, :cX]
            if cxH - cH > 0 and ff.shape[0] - cH > 0: r[cxH - cH:, :cX] = ff[ff.shape[0] - cH:, :cX]
            xf[i] = r
    _ck('xf_built', xf)   # [Task37 第四轮]
    print(f" bin2 + XCF build: {time.time()-t_b2:.1f}s", flush=True)
    tr.record('block_bin2+xcf', [H, W], [cxH, cxX], pixel_size=[raw_px, xcf_px], note='per-frame mmap bin2 -> rfft2 -> FourierCrop')

    # ═══ Step 1: P23_C 全帧搜索 ═══（时序照原版：本行先于 Step 0.5 PA 打印）
    print(f" Full-frame P23_C ({args.g_rounds} rounds, pixel_a={xcf_px:.3f})...", flush=True)
    t_s = time.time()
    # [Task37·五轮] 移位器分层：
    #   full_shifter = host PhaseShifterFast —— 供 gc / 融合 / m4 锚定 / host 搜索，
    #     在 gpu 档也恒为 host（与 CPU 路径同实现，逐位同源）；
    #   scan_shifter = GpuPhaseShifter —— 仅 --gpu-scan gpu 实验档的批量移位用。
    full_shifter = PhaseShifterFast(cxX, cxH)
    scan_shifter = _XPM.GpuPhaseShifter(cxX, cxH) if gpu_scan else None
    xf_fg = group_frames(xf, args.full_group_n) if args.full_group_n > 1 else xf
    if args.full_group_n > 1: print(f" Group full-frame: {nF} -> {xf_fg.shape[0]} (N={args.full_group_n})", flush=True)
    # [Task37·五轮] 设备栈仅在 gpu 实验档（scan/pa）需要：一律从 **host xf 上行拷贝**
    # 构建 ⇒ 设备侧输入与 CPU 完全一致（分歧只可能来自设备算子实现差）。
    xf_search = None
    if gpu_scan or gpu_pa:
        if xf_dev is not None and args.full_group_n == 1:
            xf_search = xf_dev
        else:
            xf_search = _XPM.asarray(np.ascontiguousarray(xf_fg))

    # ═══ Step 0.5【棒 3b·Task31】: PA 相位层（--phase-layer pa；裁定 K31-2）═══
    #   挂点 = xf 帧谱构建后、全帧搜索前。输出初值替代 T1 职责喂 init_shifts；
    #   链级降级逻辑原样来自棒 2.6（ref 链比例门控 REF_GATE=0.5 + adj 链 Q_FLOOR），
    #   两链皆失效（Q_med < Q_FLOOR）⇒ 初值回退全零（init_shifts=None ⇒ 原零初值路径）。
    #   off ⇒ 本块整体跳过、pa_init 恒 None ⇒ 所有搜索调用与 v10 逐位一致。
    pa_init = None
    pa_info = None
    if args.phase_layer == 'pa':
        t_pa = time.time()
        ctf_kv_pa = getattr(P23_mod, 'KV', DEFAULT_KV)
        ctf_cs_pa = getattr(P23_mod, 'CS_MM', DEFAULT_CS_MM)
        ctf_amp_pa = getattr(P23_mod, 'AMP', DEFAULT_AMP)
        ctf_bf_pa = getattr(P23_mod, 'B_FACTOR', DEFAULT_B_FACTOR)
        df_pa, cc_pa, _ = auto_df(xf_fg, pixel_a=xcf_px)   # 与 prior 生成的 template 核同源同输入
        if gpu_pa:
            # [Task37·五轮] 实验档：PA 成对估计上卡（PhaseAlignerGPU）。**默认不走**：
            # PA 输出直接决定全帧搜索初值（离散决策输入），cuFFT/bincount 归约序
            # 差会在弱信号下放大 ⇒ 默认 host（下分支，与 CPU 同代码同输入）。
            aligner = _XPM.PhaseAlignerGPU(cxX, cxH, xW, xcf_px, df_pa,
                                           kv=ctf_kv_pa, cs_mm=ctf_cs_pa,
                                           amp_w=ctf_amp_pa, bfactor=ctf_bf_pa)
            xf_pa = (xf_search if (xf_search is not None and args.full_group_n == 1)
                     else _XPM.asarray(np.ascontiguousarray(xf_fg)))
            est = aligner.estimate(xf_pa)
        else:
            # [Task37·五轮] 默认（cpu 档 + gpu 档）：host PhaseAligner，输入 = host xf_fg，
            # 与 CPU 路径**同一函数同一输入** ⇒ pa_sp 逐位同源（探针 n=2 必然一致）。
            aligner = PA_MOD.PhaseAligner(cxX, cxH, xW, xcf_px, df_pa,
                                          kv=ctf_kv_pa, cs_mm=ctf_cs_pa,
                                          amp_w=ctf_amp_pa, bfactor=ctf_bf_pa)
            est = aligner.estimate(xf_fg)
        _ck('pa_sp', est['sp'])   # [Task37 第四轮]（单点发射：两档探针行严格对齐）
        if est['chain_dead']:
            pa_init = None          # 两链皆失效 ⇒ 初值回退全零（K31-2 第 3 条）
        else:
            pa_init = np.asarray(est['sp'], np.float64).copy()
        t_pa_s = round(time.time() - t_pa, 1)
        rho = (aligner.stats['q_ref_med'] / aligner.stats['q_adj_med']
               if aligner.stats['q_adj_med'] > 0 else float('inf'))
        pa_info = dict(mode='on', df=float(df_pa), auto_cc=float(cc_pa),
                       t_pa_s=t_pa_s,
                       init='wls' if pa_init is not None else 'zero',
                       q_adj_med=aligner.stats['q_adj_med'],
                       q_ref_med=aligner.stats['q_ref_med'],
                       rho=float(rho), q_thresh=float(est['q_thresh']),
                       adj_alive=bool(est['adj_alive']), ref_alive=bool(est['ref_alive']),
                       chain_dead=bool(est['chain_dead']),
                       n_pairs=aligner.stats['n_pairs'],
                       n_pairs_used=aligner.stats['n_pairs_used'],
                       degraded_frac=float(np.mean(est['degraded'])))
        print(f" [PA] layer=pa df={df_pa:.1f}(cc={cc_pa:.4f}) Q_adj={pa_info['q_adj_med']:.1f} "
              f"Q_ref={pa_info['q_ref_med']:.1f} rho={rho:.2f} ref_alive={pa_info['ref_alive']} "
              f"chain_dead={pa_info['chain_dead']} init={pa_info['init']} "
              f"deg={pa_info['degraded_frac']:.3f} ({t_pa_s}s)", flush=True)
        print(f" [stage] phase-align layer = {t_pa_s}s", flush=True)

    if use_m4_anchored:
        # 棒 3：先 template 全局搜索生成先验（= v08 初轨迹，R1 合规），再 m4 锚定精修
        # 【棒 2】时间一致性施加在 prior 生成层（原厂 Step 1 的 template 全帧搜索）：
        #   prior 抓住漂移且平滑后，m4 锚定（μ 罚防偏离）在其邻域精修，输出继承时间连贯性。
        # 【棒 3b】PA 初值从 prior 生成层接入（T1 关闭后其职责位；T2 在 PA 初值下照常工作）。
        # 【Task37·五轮】prior 生成层后端 = --gpu-scan（默认 host）：
        #   host ⇒ prior 与 CPU 逐位同源；gpu ⇒ 4 候选批量 cuFFT（实验档）。
        #   锚定精修恒在 host（m4 语义冻结、纯 numpy，无 xp 交叉），移位器用 host 件。
        if gpu_scan:
            if args.tc_init == 'seq' or args.tc_lam > 0.0:
                sp_prior_g, _, kinfo_prior_g = p23_search_seq_gpu(
                    xf_search, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px,
                    shifter=scan_shifter, init_step=init_step, min_step=min_step,
                    kernel='template', df_init=args.df_init, beff_cfg=beff_cfg,
                    tag=f'{uid}:priorG', seq_init=(args.tc_init == 'seq'),
                    lam=args.tc_lam, init_shifts=pa_init, xf_host=xf_fg)
            else:
                sp_prior_g, _, kinfo_prior_g = p23_search_gpu(
                    xf_search, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px,
                    shifter=scan_shifter, init_step=init_step, min_step=min_step,
                    verbose=args.verbose, kernel='template', df_init=args.df_init,
                    beff_cfg=beff_cfg, tag=f'{uid}:priorG', init_shifts=pa_init,
                    xf_host=xf_fg)
            print(f" [m4-anchor] hybrid: prior(template) on GPU, m4 refinement on CPU (per design)",
                  flush=True)
            m4_shifter = full_shifter     # host 锚定专用（设备边界显式化）
            sp_global_g, al_avg, kinfo_g = p23_search_anchored(
                xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=m4_shifter,
                init_step=init_step, min_step=min_step,
                kernel='m4', df_init=args.df_init, beff_cfg=beff_cfg,
                prior=sp_prior_g, mu=args.m4_anchor_mu, tag=f'{uid}:global')
            kinfo_g['prior_df'] = kinfo_prior_g.get('df')
        else:
            if args.tc_init == 'seq' or args.tc_lam > 0.0:
                sp_prior_g, _, kinfo_prior_g = p23_search_seq(
                    xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                    init_step=init_step, min_step=min_step, kernel='template', df_init=args.df_init,
                    beff_cfg=beff_cfg, tag=f'{uid}:priorG',
                    seq_init=(args.tc_init == 'seq'), lam=args.tc_lam, init_shifts=pa_init)
            else:
                sp_prior_g, _, kinfo_prior_g = p23_search(
                    xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                    init_step=init_step, min_step=min_step, verbose=args.verbose,
                    kernel='template', df_init=args.df_init, beff_cfg=beff_cfg, tag=f'{uid}:priorG',
                    init_shifts=pa_init)
            if gpu_dev:
                print(f" [m4-anchor] gpu: prior(template) host + m4 refinement host "
                      f"(决策链全 host；--gpu-scan gpu 可换 prior 为设备档)", flush=True)
            else:
                print(f" [m4-anchor] prior(template) global done, starting anchored m4 refinement", flush=True)
            sp_global_g, al_avg, kinfo_g = p23_search_anchored(
                xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                init_step=init_step, min_step=min_step,
                kernel='m4', df_init=args.df_init, beff_cfg=beff_cfg,
                prior=sp_prior_g, mu=args.m4_anchor_mu, tag=f'{uid}:global')
            kinfo_g['prior_df'] = kinfo_prior_g.get('df')
    elif gpu_scan:
        # [Task37·五轮] 实验档：GPU 镜像搜索（4 候选批量 cuFFT；输入 = host xf 上行拷贝）。
        # 已知非逐位：sp_global ~1e-6 px 差（评分核 bincount 归约序 + cuFFT ulp），
        # 经 gc 传入 patch 搜索有翻选风险 ⇒ 默认关闭，仅供性能/诊断。
        if args.tc_init == 'seq' or args.tc_lam > 0.0:
            sp_global_g, al_avg, kinfo_g = p23_search_seq_gpu(
                xf_search, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=scan_shifter,
                init_step=init_step, min_step=min_step,
                kernel=args.kernel_global, df_init=args.df_init, beff_cfg=beff_cfg,
                tag=f'{uid}:global', seq_init=(args.tc_init == 'seq'), lam=args.tc_lam,
                init_shifts=pa_init, xf_host=xf_fg)
        else:
            sp_global_g, al_avg, kinfo_g = p23_search_gpu(
                xf_search, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=scan_shifter,
                init_step=init_step, min_step=min_step, verbose=args.verbose,
                kernel=args.kernel_global, df_init=args.df_init, beff_cfg=beff_cfg,
                tag=f'{uid}:global', init_shifts=pa_init, xf_host=xf_fg)
    else:
        # [Task37·五轮] 默认（cpu 档 + gpu 档）：host 搜索，输入 = host xf_fg。
        # gpu 档走此分支时与 CPU 路径**同一函数同一输入**（含 _pick_scan 的 host
        # 串行/线程并行分流）⇒ sp_global 逐位同源。
        if args.tc_init == 'seq' or args.tc_lam > 0.0:
            # 棒 2：时间一致性机制（T1+T2；预注册 dev/README_prereg_baton02.md）
            sp_global_g, al_avg, kinfo_g = p23_search_seq(
                xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                init_step=init_step, min_step=min_step,
                kernel=args.kernel_global, df_init=args.df_init, beff_cfg=beff_cfg,
                tag=f'{uid}:global', seq_init=(args.tc_init == 'seq'), lam=args.tc_lam,
                init_shifts=pa_init)
        else:
            sp_global_g, al_avg, kinfo_g = p23_search(
                xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                init_step=init_step, min_step=min_step, verbose=args.verbose,
                kernel=args.kernel_global, df_init=args.df_init, beff_cfg=beff_cfg, tag=f'{uid}:global',
                init_shifts=pa_init)
    print(f" [stage] full-frame search = {time.time()-t_s:.1f}s", flush=True)

    sp_global = interpolate_shifts(sp_global_g, args.full_group_n, nF)
    sp_g_range_x = [float(sp_global[:, 0].min()), float(sp_global[:, 0].max())]
    sp_g_range_y = [float(sp_global[:, 1].min()), float(sp_global[:, 1].max())]
    print(f" sp_global range: X={sp_g_range_x} Y={sp_g_range_y}", flush=True)
    tr.record('p23_fullframe', [cxH, cxX], [nF, 2], pixel_size=xcf_px, note=f'{args.g_rounds} rounds, shifts in XCF-px')

    # ═══ Step 1.5【棒 1】: 全帧离群帧检测（1.5×IQR）+ 2×B 重对齐（默认关闭）═══
    or_protect = None
    or_info = None
    if args.outlier_realign:
        if args.full_group_n > 1:
            raise SystemExit('--outlier-realign 暂不支持 --full-group-n > 1')
        t_o = time.time()
        # [Task37·五轮] 重对齐后端跟随 --gpu-scan：host（默认）⇒ 与 CPU 同实现；
        # gpu（实验档）⇒ 复用 scan_shifter（GpuPhaseShifter）的批量扫描。
        sp_global, or_info, or_genuine = outlier_realign_fullframe(
            xf, sp_global, cxX, cxH, xcf_px,
            (scan_shifter if gpu_scan else full_shifter), rounds=args.g_rounds,
            init_step=init_step, min_step=min_step, kernel=args.kernel_global,
            df_init=args.df_init, beff_cfg=beff_cfg, verbose=args.verbose,
            smooth_weight=args.smooth_weight, tag=f'{uid}:realign',
            scan_gpu=gpu_scan)
        print(f" [stage] outlier-realign(2x B={OUTLIER_B_MULT*float(args.b_factor if args.b_factor is not None else DEFAULT_B_FACTOR):.1f})"
              f" = {time.time()-t_o:.1f}s", flush=True)
        if or_genuine is not None and or_genuine.any():
            or_protect = or_genuine      # 真实位移 ⇒ 后续 smooth_1d 豁免
            print(f" 采信为真实位移的帧（免平滑）: idx={np.nonzero(or_genuine)[0].tolist()}", flush=True)
        with open(os.path.join(out_dir, f'{uid}_outlier_realign.json'), 'w') as f:
            json.dump(_js(or_info), f, indent=2)

    if args.smooth_weight > 0:
        sp_orig = sp_global.copy()
        sp_global = smooth_1d(sp_global, args.smooth_weight, protect=or_protect)
        delta = np.abs(sp_global - sp_orig)
        print(f" Smooth sp_global: weight={args.smooth_weight:.2f} max_delta={delta.max():.6f} mean_delta={delta.mean():.6f}"
              + (f" [豁免 {int(or_protect.sum())} 帧：真实位移]" if or_protect is not None else ""), flush=True)
    _ck('sp_global_final', sp_global)   # [Task37 第四轮]

    # ═══ Step 2: 全局校正（复用 xf）═══
    print(f" Global correction...", flush=True)
    t_g = time.time()
    # [Task37·五轮] gc **恒 host**（cpu 档 + gpu 档同一函数同一输入）：
    #   gc 是 patch 搜索与融合的共同输入；GPU 版（correct_global_from_xf_gpu，
    #   cuFFT irfft2 + 批量移位）与 CPU 非逐位 ⇒ 上一轮 patch 翻选的输入污染源。
    #   设备实现保留在 p23_xp（_g1 T10 仍覆盖），此处不再走。
    gc = correct_global_from_xf(xf, sp_global, cxH, xW, full_shifter, fft_workers=args.fft_workers, norm_bin2=norm_bin2)
    _ck('gc_built', gc)   # [Task37 第四轮]
    print(f" GC: {gc.shape} mean={gc.mean():.4f} ({time.time()-t_g:.1f}s)", flush=True)
    if not args.no_intermediates:
        np.save(os.path.join(out_dir, f'{uid}_gc.npy'), gc)

    # ═══ Step 3: patch 提取 ═══
    if args.patch_size_rule == 0:
        nPX, nPY = args.patch_grid
        starts, centers, psX, psY = compute_patch_centers(xW, cxH, nPX, nPY)
        patch_rule_note = "fixed-grid(5x5 default)"
    else:
        # 输出像素(Å) = raw_px * output_bin（dispatch C 表口径；4 部均在 0.5–2.0 → 512×512）
        out_px_A = float(args.pixel_size) * float(args.output_bin)
        psize = rule_patch_size(out_px_A)
        nPX = max(1, int(math.ceil(xW / psize)))
        nPY = max(1, int(math.ceil(cxH / psize)))
        starts, centers, psX, psY, nPX, nPY = compute_patch_centers_rule(xW, cxH, psize)
        patch_rule_note = f"physical-rule(out_px={out_px_A:.3f}A -> {psize}px)"
    nPatches = nPX * nPY
    print(f" Patches: {nPX}x{nPY} size={psX}x{psY} center_count={len(centers)} [{patch_rule_note}]", flush=True)
    p_cmpX = psX // 2 + 1; p_cmpY = psY
    all_patches = np.zeros((nPatches, nF, psY, psX), np.float32)
    for pi in range(nPatches):
        sx, sy = starts[pi]
        all_patches[pi] = gc[:, sy:sy + psY, sx:sx + psX]
    tr.record('patch_extract', [cxH, xW], [nPatches, nF, psY, psX], note=f'{nPatches} patches x{psX}')

    # ═══ Step 4: per-patch 搜索（df 继承全局）═══
    print(f" Per-patch P23_C ({args.p_rounds} rounds, pixel_a={xcf_px:.3f})...", flush=True)
    t_p = time.time()
    # [Task37 第三轮] patch 回退段：强制本段扫描走 host 实现
    #（进程设备态仍为 gpu，_pick_scan 的 gpu 分派在此段挂起）
    _XPM.set_force_host_scan(True)
    # [Task37·五轮] **评分核同样回 host**：第三轮只回退了扫描代码，评分核仍按设备
    # 态选到 GpuFastCTFScorer（patch 评分在 GPU 上算，bincount 原子序非逐位）——
    # 这是上一轮「patch 全 host 仍差 1–3px」的隐蔽残根之一。
    set_host_scorer(True)
    # [Task37 第三轮/五轮] patch 搜索全链 host（结构决定，冻结）：
    # --device gpu 时 patch 搜索与 CPU 完全同实现（numpy/scipy，逐位同源），
    # 且上游输入（xf / sp_global / gc / p_xcf / 移帧谱）自第五轮起也全部 host 构建
    # ⇒ patch 的离散 argmax 面对与 CPU 完全相同的输入，翻选根因消除。
    # 证据摘要：Task37 集群 12 部 CPU/GPU 对跑，nF%4!=0 的 10655/10204 sp_patch
    # 差 1.05–2.93 px（mrc cc 整除集全 1.0）；pgn=1 诊断（u1_3_63k_0001，50 帧）
    # 排除分组/尾组因素（仍 3.64 px）⇒ 差异来自上游 GPU 数值（xf_built/gc）而非
    # patch 自身代码；第五轮把上游 host 化后，patch 仅占 phase2 ~14%。
    patch_shifter = PhaseShifterFast(p_cmpX, p_cmpY)
    patches_src = [group_frames(all_patches[pi], args.patch_group_n) if args.patch_group_n > 1 else all_patches[pi] for pi in range(nPatches)]
    nF_patch = patches_src[0].shape[0]
    if args.patch_group_n > 1: print(f" Group per-patch: {nF} -> {nF_patch} per patch (N={args.patch_group_n})", flush=True)

    all_pat_shifts_src = np.zeros((nF_patch, nPatches, 2), np.float32)
    pstats = dict(calls=0, bad=0, neg=0, nwin_tot=0, nwin_use=0)
    p_dfs = None
    if args.workers > 1:
        # [Task34] patch 间无依赖 ⇒ spawn 进程池（结果逐位一致；_SCAN_EXEC 不进子进程，
        # patch 内部扫描保持串行，避免进程×线程双重超订）
        # [Task37·五轮] gpu 档同样适用：patch 段本就是 host 实现，进程池与 cpu 档等价。
        import multiprocessing as _mp
        _P2_POOL_WORKERS = max(2, min(args.workers, nPatches, os.cpu_count() or args.workers))
        tasks = [(pi, patches_src[pi], p_cmpY, p_cmpX, args.p_rounds, xcf_px,
                  init_step, min_step, args.verbose, args.kernel_patch, args.df_init,
                  beff_cfg, kinfo_g['dfs'], use_m4_anchored, args.m4_anchor_mu, uid)
                 for pi in range(nPatches)]
        print(f" [Task34] patch search parallel: pool={_P2_POOL_WORKERS}", flush=True)
        ctx = _mp.get_context('spawn')
        with ctx.Pool(processes=_P2_POOL_WORKERS) as pool:
            results = pool.map(_patch_search_task, tasks)
        for pi, sp, stats_p, dfs_p in results:
            _ck('patch_result', sp, idx=pi)   # [Task37 第四轮]（单点发射）
            all_pat_shifts_src[:, pi, :] = sp
            if p_dfs is None:
                p_dfs = dfs_p
            for kk in pstats:
                pstats[kk] += stats_p.get(kk, 0)
    # [Task37 第三轮] --device gpu 的 patch 搜索回退本 CPU 实现（与 CPU 逐位同源），
    # gpu 不再有专门 patch 分支（含 m4 混合：prior+锚定全 host，见上轮设计）。
    else:
        for pi in range(nPatches):
            tp = time.time()
            if use_m4_anchored:
                # 棒 3：先 template patch 搜索生成先验，再 m4 锚定精修（继承全局 df）
                sp_prior_p, _ = p23_patch_search(
                    patches_src[pi], p_cmpY, p_cmpX, rounds=args.p_rounds, pixel_a=xcf_px,
                    shifter=patch_shifter, init_step=init_step, min_step=min_step,
                    verbose=args.verbose, kernel='template', df_init=args.df_init,
                    beff_cfg=beff_cfg, tag=f'{uid}:priorP{pi}')
                sp, kinfo_p = p23_patch_search_anchored(
                    patches_src[pi], p_cmpY, p_cmpX, rounds=args.p_rounds, pixel_a=xcf_px,
                    shifter=patch_shifter, init_step=init_step, min_step=min_step,
                    kernel='m4', df_init=args.df_init, beff_cfg=beff_cfg,
                    inherit_dfs=kinfo_g['dfs'], prior=sp_prior_p, mu=args.m4_anchor_mu,
                    tag=f'{uid}:patch{pi}')
            else:
                sp, kinfo_p = p23_patch_search(
                    patches_src[pi], p_cmpY, p_cmpX, rounds=args.p_rounds, pixel_a=xcf_px,
                    shifter=patch_shifter, init_step=init_step, min_step=min_step,
                    verbose=args.verbose, kernel=args.kernel_patch, df_init=args.df_init,
                    beff_cfg=beff_cfg, inherit_dfs=kinfo_g['dfs'], tag=f'{uid}:patch{pi}')
            _ck('patch_result', sp, idx=pi)   # [Task37 第四轮]（单点发射，与进程池分支对齐）
            all_pat_shifts_src[:, pi, :] = sp
            if p_dfs is None:
                p_dfs = kinfo_p.get('dfs')
            for kk in pstats:
                pstats[kk] += kinfo_p.get('stats', {}).get(kk, 0)
            if pi % 5 == 0 or args.verbose:
                print(f" Patch {pi+1}/{nPatches} ({time.time()-tp:.0f}s)", flush=True)
    _XPM.set_force_host_scan(_host_scan_flag)   # [Task37·五轮] 段尾恢复运行级设置
    set_host_scorer(_host_scan_flag)
    print(f" [stage] patch search = {time.time()-t_p:.1f}s", flush=True)

    all_pat_shifts = interpolate_shifts(all_pat_shifts_src, args.patch_group_n, nF)

    if args.smooth_weight > 0:
        sp_orig = all_pat_shifts.copy()
        all_pat_shifts = smooth_1d(all_pat_shifts, args.smooth_weight)
        delta = np.abs(all_pat_shifts - sp_orig)
        print(f" Smooth sp_patch: weight={args.smooth_weight:.2f} max_delta={delta.max():.6f} mean_delta={delta.mean():.6f}", flush=True)
    _ck('sp_patch_final', all_pat_shifts)   # [Task37 第四轮]
    print(f" Interpolated patch shifts: {all_pat_shifts.shape} ({args.patch_group_n}-frame groups)", flush=True)
    tr.record('p23_perpatch', [nPatches, nF, psY, psX], [nF, nPatches, 2], pixel_size=xcf_px, note=f'{args.p_rounds} rounds each')

    # ═══ Phase 3 衔接产物 ═══
    np.save(os.path.join(out_dir, f'{uid}_sp_global.npy'), sp_global)
    np.save(os.path.join(out_dir, f'{uid}_sp_patch.npy'), all_pat_shifts)
    np.save(os.path.join(out_dir, f'{uid}_patch_centers_xcf.npy'), centers.astype(np.float32))
    # [Task36] 轨迹输出（默认关 = 不写任何文件；sp_global 定稿后、单位换算见函数注释）
    if args.trajectory:
        write_trajectory(sp_global, os.path.join(out_dir, f'{uid}_trajectory.txt'), xcf_px)
    if args.aln_mc3:
        write_aln_mc3(sp_global, os.path.join(out_dir, f'{uid}_aln.aln'), xcf_px, xb)
    with open(os.path.join(out_dir, f'{uid}_xcf_info.json'), 'w') as f:
        json.dump({
            'xb': float(xb), 'xW': int(xW), 'cxH': int(cxH), 'raw_pixel_size': raw_px,
            'xcf_pixel_size': round(xcf_px, 4), 'n_frames': nF, 'frame_H': H, 'frame_W': W,
            'search_pixel_size_arg': args.search_pixel_size, 'xcf_src': xcf_src,
            'kernel_global': args.kernel_global, 'kernel_patch': args.kernel_patch,
            'kernel_energy': args.kernel_energy,
            'm4_anchor_mu': float(args.m4_anchor_mu) if use_m4_anchored else None,
            'm4_anchor': ({'S': kinfo_g.get('S'), 'mu': kinfo_g.get('mu'),
                           'n_moved': kinfo_g.get('n_moved'), 'dev_med': kinfo_g.get('dev_med'),
                           'dev_max': kinfo_g.get('dev_max'),
                           'anchored': kinfo_g.get('anchored'),
                           'prior_df': kinfo_g.get('prior_df')}
                          if use_m4_anchored else None),
            'df_init': args.df_init,
            'tc': dict(init=args.tc_init, lam=float(args.tc_lam),
                       S=kinfo_g.get('tc', {}).get('S'), lamS=kinfo_g.get('tc', {}).get('lamS')),
            'phase_layer': args.phase_layer,          # ★ 棒 3b：PA 相位层（K31-2）
            'pa': _js(pa_info),                       # t_pa_s / 链级 Q / 降级信号
            'beff_cfg': {k: (list(v) if isinstance(v, tuple) else v)
                                                  for k, v in beff_cfg.items()},
        }, f, indent=2)
    # ★ 核级统计（bad/neg = 非物理或拟合失败的调用数；guard 处置见报告）
    with open(os.path.join(out_dir, f'{uid}_kernel_info.json'), 'w') as f:
        json.dump({'global': _js(kinfo_g),
                   'patch': _js(dict(pstats=pstats, dfs=p_dfs))}, f, indent=2)
    print(f" kernel stats: global={kinfo_g.get('stats')} patch={pstats}", flush=True)
    print(f" df used: global df_med={kinfo_g['df']:.1f} ({kinfo_g['df_source']})", flush=True)
    print(f" Saved: sp_global, sp_patch, patch_centers, xcf_info for Phase 3", flush=True)

    # ═══ Step 5: 融合 ═══
    print(f" Fusion...", flush=True)
    tf = time.time()
    if args.workers > 1:
        # [Task34] 帧级线程并行（逐位一致，见 fuse_and_average_p 注释）
        # [Task37·五轮] gpu 档同样适用（融合本就 host，与 cpu 档等价）
        aligned = fuse_and_average_p(gc, starts, all_pat_shifts, centers, psX, psY,
                                     xW, cxH, _SCAN_EXEC, verbose=args.verbose)
    else:
        aligned = fuse_and_average(gc, starts, all_pat_shifts, centers, psX, psY, xW, cxH, verbose=args.verbose)
    print(f" Fusion: {aligned.shape} mean={aligned.mean():.4f} ({time.time()-tf:.0f}s)", flush=True)
    tr.record('fusion', [nF, cxH, xW], list(aligned.shape), pixel_size=xcf_px, note='exponential distance weighted')

    # ═══ Step 6: 落盘 ═══
    if not args.no_intermediates:
        np.save(os.path.join(out_dir, f'{uid}_aligned.npy'), aligned)
        mrc_path = os.path.join(out_dir, f'{uid}_aligned.mrc')
        write_mrc(aligned, mrc_path, pixel_size=xcf_px)
        print(f" Saved: aligned.mrc ({os.path.getsize(mrc_path)/1e6:.0f}MB, pixel={xcf_px:.3f}A)", flush=True)

    total_time = round(time.time() - t0, 1)
    report = {
        'stage': 'S2', 'uid': uid, 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'total_time_s': total_time, 'code': 'phase2_fast_棒4',
        'workers': int(args.workers),
        **({'device': args.device,
            'gpu_backends': {'xcf': args.gpu_xcf, 'pa': args.gpu_pa,
                             'scan': args.gpu_scan, 'gc': 'host', 'patch': 'host',
                             'fusion': 'host', 'phase3': 'gpu'}}
           if args.device == 'gpu' else {}),
        'kernel': {'global': args.kernel_global, 'patch': args.kernel_patch, 'df_init': args.df_init},
        'phase_layer': args.phase_layer,                      # ★ 棒 3b（Task31 v31）
        't_pa_s': (pa_info or {}).get('t_pa_s'),              # PA 层耗时（并入 phase2 计时，单列）
        'global_params': {'raw_pixel_size': raw_px, 'frame_H': H, 'frame_W': W, 'n_frames': nF, 's1_dtype': str(src.dtype)},
        'stage_params': {'xb': round(xb, 4), 'xcf_pixel_size': round(xcf_px, 4),
                         'xcf_dims_real': [cxH, xW], 'xcf_dims_cmp': [cxH, cxX],
                         'patch_grid': [nPX, nPY], 'patch_size': [psY, psX], 'n_patches': nPatches,
                         'xcf_src': xcf_src},
        'shift_flow': {'source': 'P23_C (XCF-px)', 'sp_global_XCF_range_X': sp_g_range_x, 'sp_global_XCF_range_Y': sp_g_range_y},
        'transform_chain': tr.to_list(),
        'aligned_output': {'shape': list(aligned.shape), 'pixel_size': round(xcf_px, 4),
                           'mean': float(aligned.mean()), 'std': float(aligned.std())},
    }
    with open(os.path.join(out_dir, f'{uid}_stage2_report.json'), 'w') as f: json.dump(report, f, indent=2)
    with open(os.path.join(out_dir, f'{uid}_phase2_metrics.json'), 'w') as f:
        json.dump({'uid': uid, 'elapsed_s': total_time, 'aligned_shape': list(aligned.shape),
                   'aligned_mean': float(aligned.mean()), 'status': 'PASS'}, f, indent=2)
    print(f" Done: {total_time}s", flush=True)


if __name__ == '__main__':
    main()
