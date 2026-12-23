#!/usr/bin/env python3
""" Phase 2 [棒 4]：P23_C 全帧 + per-patch 对齐 -> 指数量距离融合
    与 `codes/` 落盘版（棒 3）**结构相同**，唯一区别是评分核可切换：

      --kernel-global {template,beff}   ← 全帧搜索用哪个核
      --kernel-patch  {template,beff}   ← per-patch 搜索用哪个核
      --df-init       {auto,scan}       ← 核内散焦初值来源
                                          auto = 模板 auto_df（200 bins, 1D 相关）
                                          scan = Task01 scan_df（3200 bins, CTF² 残差）
      --beff-*                          ← beff 核的窗/分箱/守卫参数

★ 模板路径（kernel=template + df-init=auto）与 `codes/` 落盘版**逐行相同**，
  用于跑出「上一版」基线。
★ `parabola_scan_opt` / 搜索规则 / 融合 / 落盘 一行未改。
★ beff 核返回 −B_eff（argmax ⇒ 越小越好），接口与 `FastCTFScorer.fast_score` 一致。

════════════════════════════════════════════════════════════════════
【棒 2 时间一致性机制】（dev02；预注册 = dev/README_prereg_baton02.md）

  T1 序贯预测初始化（--tc-init seq，默认）：帧 k 搜索起点 = 已解帧线性外推
     2·sp[k−1] − sp[k−2]；前向 pass 逐帧定位置（参考 = 已对齐帧和谱）。
     治大漂移丢失（原版每帧从 0 起步、8 轮动态范围 ~±3 Å，10655 型 55px 漂移追不上）。
  T2 二阶差分罚（--tc-lam λ，默认 1.0）：精修轮帧 k 轴扫描候选 c 的罚
     lamS·(d2[k−1]²+d2[k]²+d2[k+1]²)，lamS=λ·S·nF（S=序贯后平均谱得分，SUM 尺度
     推导同棒 1 _anchored_parabola_scan；S≤0 ⇒ 罚关闭守卫）。
     治 even-odd 抖动（12/12 案例 zigzag 高于 mc3）。

  退化：--tc-init indep --tc-lam 0 ⇒ Step 1 走原版 p23_search（逐位一致）。
  `p23_search` / `parabola_scan_opt` 原文一行未改（新机制全部在独立函数里）。
════════════════════════════════════════════════════════════════════
"""
import sys, os, time, json, math, copy as _copy, numpy as np
from concurrent.futures import ThreadPoolExecutor

# ═══════════════════════════════════════════════════════════════
# [Task74] --workers > 1 parallel infrastructure (default 1 = original serial)
# Ported minimally from Task34/p23v11prod after p23v10_f25 branch split:
#   * candidate-level thread pool for the 4 independent parabola evaluations
#     (template, T2-penalized, and f25's M4 anchored scans);
#   * per-patch spawn process pool (patch searches are independent);
#   * frame-level fusion via worker contributions, parent adds in frame order.
# No search state, step schedule, parameter, threshold, or candidate order changes.
# M4Scorer.stats has mutable call counters, so threaded candidate evaluations use
# shallow copies with private stats and merge exact integer deltas afterwards.
# ═══════════════════════════════════════════════════════════════
_SCAN_EXEC = None
_P2_POOL_WORKERS = 1


def _thread_pool(workers):
    return ThreadPoolExecutor(max_workers=max(2, min(int(workers), 8)))


def _score_one_threadsafe(fs, current):
    """Return (score, stat_delta); only M4Scorer owns mutable call counters."""
    st = getattr(fs, 'stats', None)
    if st is None:
        return fs.fast_score(current), None
    clone = _copy.copy(fs)
    clone.stats = dict(st)
    score = clone.fast_score(current)
    delta = (int(clone.stats.get('calls', 0)) - int(st.get('calls', 0)),
             int(clone.stats.get('bad', 0)) - int(st.get('bad', 0)))
    return score, delta


def _merge_parallel_stats(fs, items):
    st = getattr(fs, 'stats', None)
    if st is None:
        return
    for _, delta in items:
        if delta is not None:
            st['calls'] = st.get('calls', 0) + delta[0]
            st['bad'] = st.get('bad', 0) + delta[1]

# ═══════════════════════════════════════════════════════════════
# smooth shifts — 3-point weighted moving average（模板原样）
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
# 【棒 1 新增】全帧位移离群检测 + 2×B 重对齐（默认关闭）
#   依据 `../Unbend_global-patch.md` 第 6 行（unblur full-frame 做法）：
#   「用『原始位移偏离平滑曲线 > 1.5×IQR』判离群，离群帧用 2× B-factor 重新对齐，
#     仍显著不同则采信为真实位移。」
# ═══════════════════════════════════════════════════════════════
OUTLIER_IQR_K = 1.5      # 离群判据倍数（原文 1.5×IQR，固定）
OUTLIER_B_MULT = 2.0     # 重对齐的 B-factor 倍数（原文 2×，固定）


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
import RefineCPU_P23_v8_ablation_SNR_plus_02_v02 as P23_mod
import _beff_core as BC
import _m4_energy as M4   # ★ Task16 棒 1：M4 差分基线能量核（独立新核，默认不启用）

from RefineCPU_P23_v8_ablation_SNR_plus_02_v02 import (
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

    模板：U,V = meshgrid(u, vf, indexing='ij')  # (cxX,cxH)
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
        fSX = sx * (2.0 * np.pi / self.Nx)
        fSY = sy * (2.0 * np.pi / self.Ny)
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
# 【棒 4 新增】评分核工厂：template(fast_score) / beff(−B_eff) × df-init(auto/scan)
# ═══════════════════════════════════════════════════════════════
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
        fs = FastCTFScorer(df, cxH, cxX, pixel_a=pixel_a, kv=kv, cs_mm=cs,
                           amp_w=amp, bfactor=bfactor)
        info = dict(kind='template', df=float(df),
                    dfs=np.full(int((beff_cfg or {}).get('nsec', 12)), float(df)),
                    df_source=src)
        log(f"   [kernel] template  df={df:.1f} ({src})")
        return fs, info

    # ── m4（Task16 棒 1：差分基线能量核 E=Σ_峰(峰顶窗谱均值 − 固定基线)，见 _m4_energy.py）──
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
# [Task74] parallel candidate scans.  Each candidate is computed independently
# and mapped back in original `da` order; fit/return math below is verbatim
# equivalent to the untouched serial functions above/below.
# ═══════════════════════════════════════════════════════════════
def parabola_scan_opt_p(da, al, xf, sp, k, axis, fs, shifter, pixel_a, oc=None):
    """Threaded 4-candidate variant of P23_mod.parabola_scan_opt."""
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
        return _score_one_threadsafe(fs, current)

    items = list(_SCAN_EXEC.map(_eval, da))
    _merge_parallel_stats(fs, items)
    y = np.array([it[0] for it in items])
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
        return vertex_x, y[idx], oc
    return da[idx], y[idx], oc


def _tc_parabola_scan_p(da, al, xf, sp, k, axis, fs, shifter, pixel_a, lamS):
    """Threaded variant of _tc_parabola_scan; each candidate gets its own v."""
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
        sc, delta = _score_one_threadsafe(fs, current)
        if lamS > 0.0:
            cand = sx if axis == 0 else sy
            sc = sc - lamS * _tc_d2_three(v.copy(), k, cand)
        return sc, delta

    items = list(_SCAN_EXEC.map(_eval, da))
    _merge_parallel_stats(fs, items)
    y = np.array([it[0] for it in items])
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
        return vertex_x, y[idx], oc
    return da[idx], y[idx], oc


def _anchored_parabola_scan_p(da, al, xf, sp, k, axis, fs, shifter, pixel_a,
                              prior, muS_nF):
    """Threaded variant of f25's _anchored_parabola_scan (M4 anchor penalty)."""
    ox, oy = sp[k, 0], sp[k, 1]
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
        pen = muS_nF * ((sx - prior[k, 0]) ** 2 + (sy - prior[k, 1]) ** 2)
        sc, delta = _score_one_threadsafe(fs, current)
        return sc - pen, delta

    items = list(_SCAN_EXEC.map(_eval, da))
    _merge_parallel_stats(fs, items)
    y = np.array([it[0] for it in items])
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
        return vertex_x, y[idx], oc
    return da[idx], y[idx], oc


def _pick_scan(kernel_fn, parallel_fn, *a, **kw):
    if _SCAN_EXEC is not None:
        return parallel_fn(*a, **kw)
    return kernel_fn(*a, **kw)


# ═══════════════════════════════════════════════════════════════
# p23_search（模板逻辑逐行相同，只把 shifter / 评分核参数化）
# ═══════════════════════════════════════════════════════════════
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
                                    da, al, xf, sp, k, 0, fs, shifter, pixel_a)
            nsx = sp[k, 0] + bdx / pixel_a
            nc = shifter.shift(xf[k], -nsx, -oy)
            al = al - oc + nc; sp[k, 0] = nsx
            if abs(bdx) > max_dx: max_dx = abs(bdx)

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdy, _, oc = _pick_scan(parabola_scan_opt, parabola_scan_opt_p,
                                    da, al, xf, sp, k, 1, fs, shifter, pixel_a)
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
                              tag='', log=print):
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


# ── 棒 4：按输出像素（Å）定 patch 尺寸（定值写死，unbend 原文第 7–8 行）──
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
    ★ 尺度（2026-09-26 bugfix）：本扫描与模板 parabola_scan_opt 同口径，fast_score 吃的是
      SUM 尺度谱（al 为 nF 帧之和，fast_score(nF·X)=nF²·fast_score(X)），故 k 帧罚项在
      SUM 尺度 = μ·S·nF·‖cand−prior‖²（对应平均尺度目标 E_avg − μ·S·mean_k‖Δk‖²）。
      第一版误写成 μ·S/nF（差 nF² 倍，锚定失效，门内网格 μ-无关性暴露后修正）。
    只计 frame k 的罚项（其余帧的罚项在本次单帧扫描中为常数，不影响 argmax/顶点）。
    模板 parabola_scan_opt 原文一行未碰（本函数为独立新实现）。"""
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
            bdx, _, oc = _pick_scan(_anchored_parabola_scan, _anchored_parabola_scan_p,
                                    da, al, xf, sp, k, 0, fs, shifter, pixel_a, prior, muS)
            nsx = sp[k, 0] + bdx / pixel_a
            nc = shifter.shift(xf[k], -nsx, -oy)
            al = al - oc + nc
            sp[k, 0] = nsx

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdy, _, oc = _pick_scan(_anchored_parabola_scan, _anchored_parabola_scan_p,
                                    da, al, xf, sp, k, 1, fs, shifter, pixel_a, prior, muS)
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
    sp, _, kinfo = p23_search_anchored(p_xcf, p_cmpX, p_cmpY, rounds=rounds, pixel_a=pixel_a,
                                       shifter=shifter, init_step=init_step, min_step=min_step,
                                       kernel=kernel, df_init=df_init, beff_cfg=beff_cfg,
                                       inherit_dfs=inherit_dfs, prior=prior, mu=mu, tag=tag)
    return sp, kinfo


# ═══════════════════════════════════════════════════════════════
# 【Task25 棒 2】轨迹时间一致性：T1 序贯预测初始化 + T2 二阶差分罚
#   （预注册 dev/README_prereg_baton02.md；p23_search/parabola_scan_opt 原文未动）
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
    """parabola_scan_opt 的 T2 罚版（语义照抄模板；lamS=0 时罚为零）。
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
        sc = fs.fast_score(current)
        if lamS > 0.0:
            cand = sx if axis == 0 else sy
            sc = sc - lamS * _tc_d2_three(v, k, cand)
        scores.append(sc)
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


def p23_search_seq(xf, cxX, cxH, rounds=8, pixel_a=1.040, shifter=None,
                   init_step=DEFAULT_INIT_STEP, min_step=DEFAULT_MIN_STEP,
                   kernel='template', df_init='auto', beff_cfg=None, tag='', log=print,
                   seq_init=True, lam=TC_LAM_DEFAULT):
    """【棒 2】T1 序贯预测初始化 + T2 二阶差分罚（时间一致性机制）。

    · T1 前向 pass（seq_init=True）：帧 k 初值 = 2·sp[k−1] − sp[k−2]（k=0 锚 0，
      k=1 复制 sp[0]）；维护已对齐帧和谱 al_done，帧 k 的轴扫描评分 =
      fast_score(al_done ± 候选)（参考随 pass 前进变好）；每帧一次 x/y 扫描
      （da=±init_step，无罚——序贯时 T2 的 s_{k+1} 项不完整，职责分开）。
    · rounds 精修：时刻表（st/sa/fr 冻结）与原版同构、从零起计；
      扫描用 _tc_parabola_scan（lamS>0 时带 T2 罚）。
    · 退化路径（seq_init=False 且 lam=0）由调用方走原版 p23_search，本函数不承担。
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

    sp = np.zeros((nF, 2), np.float64)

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
                                       shifter, pixel_a, oc=oc)
                ns = sp[k, axis] + bd / pixel_a
                if axis == 0:
                    nc = shifter.shift(xf[k], -ns, -sp[k, 1])
                else:
                    nc = shifter.shift(xf[k], -sp[k, 0], -ns)
                al_done = al_done - oc + nc
                sp[k, axis] = ns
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
                                    da, al, xf, sp, k, 0, fs, shifter, pixel_a, lamS)
            nsx = sp[k, 0] + bdx / pixel_a
            nc = shifter.shift(xf[k], -nsx, -oy)
            al = al - oc + nc; sp[k, 0] = nsx
            if abs(bdx) > max_dx: max_dx = abs(bdx)

            ox, oy = float(sp[k, 0]), float(sp[k, 1])
            bdy, _, oc = _pick_scan(_tc_parabola_scan, _tc_parabola_scan_p,
                                    da, al, xf, sp, k, 1, fs, shifter, pixel_a, lamS)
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
# fuse_and_average（模板原样，未改）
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
# [Task74] frame-level threaded fusion: identical contribution math to the
# original loop; the parent alone performs `output += contrib` in frame order.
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
# [Task74] per-patch spawn workers.  The child must reproduce the parent's
# module-level optical parameters and the *current* f25 M4 baseline state
# (guard-accepted self vs ref, and gamma).  Spawn re-imports modules with
# defaults, so these are passed explicitly through the pool initializer.
# ═══════════════════════════════════════════════════════════════
def _p2_worker_init(cfg):
    global _SCAN_EXEC, _P2_POOL_WORKERS
    _SCAN_EXEC = None
    _P2_POOL_WORKERS = 1
    P23_mod.KV = float(cfg['kv'])
    P23_mod.CS_MM = float(cfg['cs_mm'])
    P23_mod.AMP = float(cfg['amp'])
    P23_mod.B_FACTOR = float(cfg['bfactor'])
    M4.BASELINE_MODE = cfg['baseline_mode']
    M4.SELF_GAMMA = float(cfg['self_gamma'])


def _patch_search_task(a):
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
    # ── 棒 5 PART 2 §6.1：m4 基线模式（ref=固定基线=棒 2 逐位；self=γ×当前谱全带最小）──
    p.add_argument('--m4-baseline', type=str, default='ref', choices=['ref', 'self'],
                   help='m4 能量核基线模式（默认 ref = 棒 2 正式行为逐位不变）')
    p.add_argument('--m4-self-gamma', type=float, default=None,
                   help='Task69 R1: override self-baseline gamma (None = module default 1.10)')
    p.add_argument('--m4-baseline-level', type=str, default='both', choices=['both', 'global', 'patch'],
                   help='Task69 R1: apply --m4-baseline mode at this level only')
    p.add_argument('--m4-dev-guard', action='store_true',
                   help='Task69 R6: prefilter (anchored & nbands>=min & S/ref_min>min) then run self '
                        'and accept only if dev_med(self) < dev_med(ref); else keep ref result')
    p.add_argument('--m4-dev-min-bands', type=int, default=6)
    p.add_argument('--m4-dev-sref-min', type=float, default=0.20)
    p.add_argument('--m4-dev-ratio-max', type=float, default=0.0,
                   help='Task69 R10: require range(sp_global_ref)/range(sp_prior) < this (0=off)')
    # ── 棒 2：轨迹时间一致性（T1 序贯初始化 + T2 二阶差分罚；预注册冻结）──
    p.add_argument('--tc-init', type=str, default='seq', choices=['indep', 'seq'],
                   help='T1 序贯预测初始化（seq=开，治大漂移；indep=独立逐帧=原版行为）')
    p.add_argument('--tc-lam', type=float, default=TC_LAM_DEFAULT,
                   help='T2 二阶差分罚强度 λ（0=关；预注册候选 {0.3,1.0,3.0}，默认 1.0）')
    p.add_argument('--workers', type=int, default=1,
                   help='[Task74] >1 = candidate threads + per-patch spawn workers + '
                        'frame-level threaded fusion (bitwise-equivalent); default 1 = original serial')
    args = p.parse_args()

    global _SCAN_EXEC, _P2_POOL_WORKERS
    if args.workers > 1:
        _SCAN_EXEC = _thread_pool(args.workers)

    use_m4_anchored = (args.kernel_energy == 'm4')

    # 棒 5 PART 2 §6.1：基线模式注入（模块级默认，M4Scorer 构造时读取；ref ⇒ 逐位）
    if use_m4_anchored and args.m4_baseline != 'ref':
        M4.BASELINE_MODE = args.m4_baseline
        if args.m4_self_gamma is not None:
            M4.SELF_GAMMA = float(args.m4_self_gamma)
        print(f"[m4-baseline] mode={M4.BASELINE_MODE} gamma={M4.SELF_GAMMA} (棒 5 修复/Task69)", flush=True)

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
    print(f" bin2 + XCF build: {time.time()-t_b2:.1f}s", flush=True)
    tr.record('block_bin2+xcf', [H, W], [cxH, cxX], pixel_size=[raw_px, xcf_px], note='per-frame mmap bin2 -> rfft2 -> FourierCrop')

    # ═══ Step 1: P23_C 全帧搜索 ═══
    print(f" Full-frame P23_C ({args.g_rounds} rounds, pixel_a={xcf_px:.3f})...", flush=True)
    t_s = time.time()
    full_shifter = PhaseShifterFast(cxX, cxH)
    xf_fg = group_frames(xf, args.full_group_n) if args.full_group_n > 1 else xf
    if args.full_group_n > 1: print(f" Group full-frame: {nF} -> {xf_fg.shape[0]} (N={args.full_group_n})", flush=True)

    if use_m4_anchored:
        # 棒 3：先 template 全局搜索生成先验（= v08 初轨迹，R1 合规），再 m4 锚定精修
        # 【棒 2】时间一致性施加在 prior 生成层（原厂 Step 1 的 template 全帧搜索）：
        #   prior 抓住漂移且平滑后，m4 锚定（μ 罚防偏离）在其邻域精修，输出继承时间连贯性。
        if args.tc_init == 'seq' or args.tc_lam > 0.0:
            sp_prior_g, _, kinfo_prior_g = p23_search_seq(
                xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                init_step=init_step, min_step=min_step, kernel='template', df_init=args.df_init,
                beff_cfg=beff_cfg, tag=f'{uid}:priorG',
                seq_init=(args.tc_init == 'seq'), lam=args.tc_lam)
        else:
            sp_prior_g, _, kinfo_prior_g = p23_search(
                xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                init_step=init_step, min_step=min_step, verbose=args.verbose,
                kernel='template', df_init=args.df_init, beff_cfg=beff_cfg, tag=f'{uid}:priorG')
        print(f" [m4-anchor] prior(template) global done, starting anchored m4 refinement", flush=True)
        if use_m4_anchored:
            M4.BASELINE_MODE = args.m4_baseline if args.m4_baseline_level in ('both', 'global') else 'ref'
        sp_global_g, al_avg, kinfo_g = p23_search_anchored(
            xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
            init_step=init_step, min_step=min_step,
            kernel='m4', df_init=args.df_init, beff_cfg=beff_cfg,
            prior=sp_prior_g, mu=args.m4_anchor_mu, tag=f'{uid}:global')
        kinfo_g['prior_df'] = kinfo_prior_g.get('df')
        m4_dev_info = None
        if use_m4_anchored and args.m4_dev_guard:
            _st = kinfo_g.get('stats') or {}
            _rmin = _st.get('ref_min') or []
            _rmin_sum = float(np.sum(_rmin)) if len(_rmin) else 0.0
            _sref = (float(kinfo_g.get('S') or 0.0) / _rmin_sum) if _rmin_sum > 0 else 0.0
            def _amp_range(a):
                a = np.asarray(a, np.float64)
                return float((a[:, 0].max() - a[:, 0].min()) + (a[:, 1].max() - a[:, 1].min()))
            _rng_prior = _amp_range(sp_prior_g)
            _rng_ref = _amp_range(sp_global_g)
            _ratio_range = _rng_ref / max(_rng_prior, 1e-12)
            _ratio_ok = (float(args.m4_dev_ratio_max) <= 0 or _ratio_range < float(args.m4_dev_ratio_max))
            _pre = bool(kinfo_g.get('anchored', False)
                        and int(kinfo_g.get('n_bands') or 0) >= int(args.m4_dev_min_bands)
                        and _sref > float(args.m4_dev_sref_min) and _ratio_ok)
            _dev_ref = float(kinfo_g.get('dev_med') or 0.0)
            m4_dev_info = dict(pre=_pre, sref=float(_sref), n_bands=kinfo_g.get('n_bands'),
                               anchored=bool(kinfo_g.get('anchored', False)),
                               ratio_range=float(_ratio_range), ratio_max=float(args.m4_dev_ratio_max),
                               ratio_ok=bool(_ratio_ok), dev_ref=_dev_ref, accepted=False,
                               gamma=float(args.m4_self_gamma) if args.m4_self_gamma is not None else float(M4.SELF_GAMMA))
            print(f"[m4-dev-guard] pre={_pre} sref={_sref:.3f} n_bands={kinfo_g.get('n_bands')} "
                  f"anchored={kinfo_g.get('anchored')} ratio_range={_ratio_range:.4f} ratio_ok={_ratio_ok} "
                  f"dev_ref={_dev_ref:.5f}", flush=True)
            if _pre:
                if args.m4_self_gamma is not None:
                    M4.SELF_GAMMA = float(args.m4_self_gamma)
                M4.BASELINE_MODE = 'self'
                sp_s, al_s, kinfo_s = p23_search_anchored(
                    xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                    init_step=init_step, min_step=min_step,
                    kernel='m4', df_init=args.df_init, beff_cfg=beff_cfg,
                    prior=sp_prior_g, mu=args.m4_anchor_mu, tag=f'{uid}:global_devguard_self')
                _dev_self = kinfo_s.get('dev_med')
                m4_dev_info['dev_self'] = None if _dev_self is None else float(_dev_self)
                m4_dev_info['dev_ratio'] = (float(_dev_self) / _dev_ref) if (_dev_self is not None and _dev_ref > 0) else None
                _accept = bool(kinfo_s.get('anchored', False) and _dev_self is not None
                               and _dev_ref > 0 and float(_dev_self) < _dev_ref)
                m4_dev_info['accepted'] = _accept
                if _accept:
                    sp_global_g, al_avg, kinfo_g = sp_s, al_s, kinfo_s
                    kinfo_g['prior_df'] = kinfo_prior_g.get('df')
                    M4.BASELINE_MODE = 'self'
                else:
                    M4.BASELINE_MODE = 'ref'
                print(f"[m4-dev-guard] dev_self={_dev_self} ratio={m4_dev_info.get('dev_ratio')} "
                      f"accepted={_accept}", flush=True)
            if not (m4_dev_info.get('accepted', False)):
                M4.BASELINE_MODE = 'ref'
    else:
        if args.tc_init == 'seq' or args.tc_lam > 0.0:
            # 棒 2：时间一致性机制（T1+T2；预注册 dev/README_prereg_baton02.md）
            sp_global_g, al_avg, kinfo_g = p23_search_seq(
                xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                init_step=init_step, min_step=min_step,
                kernel=args.kernel_global, df_init=args.df_init, beff_cfg=beff_cfg,
                tag=f'{uid}:global', seq_init=(args.tc_init == 'seq'), lam=args.tc_lam)
        else:
            sp_global_g, al_avg, kinfo_g = p23_search(
                xf_fg, cxX, cxH, rounds=args.g_rounds, pixel_a=xcf_px, shifter=full_shifter,
                init_step=init_step, min_step=min_step, verbose=args.verbose,
                kernel=args.kernel_global, df_init=args.df_init, beff_cfg=beff_cfg, tag=f'{uid}:global')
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
        sp_global, or_info, or_genuine = outlier_realign_fullframe(
            xf, sp_global, cxX, cxH, xcf_px, full_shifter, rounds=args.g_rounds,
            init_step=init_step, min_step=min_step, kernel=args.kernel_global,
            df_init=args.df_init, beff_cfg=beff_cfg, verbose=args.verbose,
            smooth_weight=args.smooth_weight, tag=f'{uid}:realign')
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

    # ═══ Step 2: 全局校正（复用 xf）═══
    print(f" Global correction...", flush=True)
    t_g = time.time()
    gc = correct_global_from_xf(xf, sp_global, cxH, xW, full_shifter, fft_workers=args.fft_workers, norm_bin2=norm_bin2)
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
    patch_shifter = PhaseShifterFast(p_cmpX, p_cmpY)
    patches_src = [group_frames(all_patches[pi], args.patch_group_n) if args.patch_group_n > 1 else all_patches[pi] for pi in range(nPatches)]
    nF_patch = patches_src[0].shape[0]
    if args.patch_group_n > 1: print(f" Group per-patch: {nF} -> {nF_patch} per patch (N={args.patch_group_n})", flush=True)

    all_pat_shifts_src = np.zeros((nF_patch, nPatches, 2), np.float32)
    pstats = dict(calls=0, bad=0, neg=0, nwin_tot=0, nwin_use=0)
    p_dfs = None
    if use_m4_anchored:
        if args.m4_dev_guard:
            M4.BASELINE_MODE = 'self' if (m4_dev_info and m4_dev_info.get('accepted', False)) else 'ref'
            print(f"[m4-dev-guard patch] mode={M4.BASELINE_MODE} gamma={M4.SELF_GAMMA}", flush=True)
        else:
            M4.BASELINE_MODE = args.m4_baseline if args.m4_baseline_level in ('both', 'patch') else 'ref'
            print(f"[m4-baseline level] global={args.m4_baseline if args.m4_baseline_level in ('both','global') else 'ref'} "
                  f"patch={M4.BASELINE_MODE} gamma={M4.SELF_GAMMA}", flush=True)
    if args.workers > 1:
        # [Task74] patches are independent.  Each spawned worker runs the exact
        # serial patch routine; optical globals + current M4 baseline mode/gamma
        # are injected in the initializer (spawn does not inherit module state).
        import multiprocessing as _mp
        _P2_POOL_WORKERS = max(2, min(args.workers, nPatches, os.cpu_count() or args.workers))
        child_cfg = dict(kv=getattr(P23_mod, 'KV', DEFAULT_KV),
                         cs_mm=getattr(P23_mod, 'CS_MM', DEFAULT_CS_MM),
                         amp=getattr(P23_mod, 'AMP', DEFAULT_AMP),
                         bfactor=getattr(P23_mod, 'B_FACTOR', DEFAULT_B_FACTOR),
                         baseline_mode=getattr(M4, 'BASELINE_MODE', 'ref'),
                         self_gamma=float(getattr(M4, 'SELF_GAMMA', 1.10)))
        tasks = [(pi, patches_src[pi], p_cmpY, p_cmpX, args.p_rounds, xcf_px,
                  init_step, min_step, args.verbose, args.kernel_patch, args.df_init,
                  beff_cfg, kinfo_g['dfs'], use_m4_anchored, args.m4_anchor_mu, uid)
                 for pi in range(nPatches)]
        print(f" [Task74] patch search parallel: pool={_P2_POOL_WORKERS} "
              f"child_cfg={child_cfg}", flush=True)
        ctx = _mp.get_context('spawn')
        with ctx.Pool(processes=_P2_POOL_WORKERS, initializer=_p2_worker_init,
                      initargs=(child_cfg,)) as pool:
            results = pool.map(_patch_search_task, tasks)
        for pi, sp, stats_p, dfs_p in results:
            all_pat_shifts_src[:, pi, :] = sp
            if p_dfs is None:
                p_dfs = dfs_p
            for kk in pstats:
                pstats[kk] += stats_p.get(kk, 0)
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
            all_pat_shifts_src[:, pi, :] = sp
            if p_dfs is None:
                p_dfs = kinfo_p.get('dfs')
            for kk in pstats:
                pstats[kk] += kinfo_p.get('stats', {}).get(kk, 0)
            if pi % 5 == 0 or args.verbose:
                print(f" Patch {pi+1}/{nPatches} ({time.time()-tp:.0f}s)", flush=True)
    print(f" [stage] patch search = {time.time()-t_p:.1f}s", flush=True)

    all_pat_shifts = interpolate_shifts(all_pat_shifts_src, args.patch_group_n, nF)

    if args.smooth_weight > 0:
        sp_orig = all_pat_shifts.copy()
        all_pat_shifts = smooth_1d(all_pat_shifts, args.smooth_weight)
        delta = np.abs(all_pat_shifts - sp_orig)
        print(f" Smooth sp_patch: weight={args.smooth_weight:.2f} max_delta={delta.max():.6f} mean_delta={delta.mean():.6f}", flush=True)
    print(f" Interpolated patch shifts: {all_pat_shifts.shape} ({args.patch_group_n}-frame groups)", flush=True)
    tr.record('p23_perpatch', [nPatches, nF, psY, psX], [nF, nPatches, 2], pixel_size=xcf_px, note=f'{args.p_rounds} rounds each')

    # ═══ Phase 3 衔接产物 ═══
    np.save(os.path.join(out_dir, f'{uid}_sp_global.npy'), sp_global)
    np.save(os.path.join(out_dir, f'{uid}_sp_patch.npy'), all_pat_shifts)
    np.save(os.path.join(out_dir, f'{uid}_patch_centers_xcf.npy'), centers.astype(np.float32))
    with open(os.path.join(out_dir, f'{uid}_xcf_info.json'), 'w') as f:
        json.dump({
            'xb': float(xb), 'xW': int(xW), 'cxH': int(cxH), 'raw_pixel_size': raw_px,
            'xcf_pixel_size': round(xcf_px, 4), 'n_frames': nF, 'frame_H': H, 'frame_W': W,
            'search_pixel_size_arg': args.search_pixel_size, 'xcf_src': xcf_src,
            'kernel_global': args.kernel_global, 'kernel_patch': args.kernel_patch,
            'kernel_energy': args.kernel_energy,
            'm4_anchor_mu': float(args.m4_anchor_mu) if use_m4_anchored else None,
            'm4_baseline': args.m4_baseline if use_m4_anchored else None,
            'm4_baseline_level': args.m4_baseline_level if use_m4_anchored else None,
            'm4_dev_guard': (m4_dev_info if use_m4_anchored else None),
            'm4_self_gamma': float(M4.SELF_GAMMA) if (use_m4_anchored and args.m4_baseline != 'ref') else None,
            'm4_anchor': ({'S': kinfo_g.get('S'), 'mu': kinfo_g.get('mu'),
                           'n_moved': kinfo_g.get('n_moved'), 'dev_med': kinfo_g.get('dev_med'),
                           'dev_max': kinfo_g.get('dev_max'),
                           'anchored': kinfo_g.get('anchored'),
                           'prior_df': kinfo_g.get('prior_df')}
                          if use_m4_anchored else None),
            'df_init': args.df_init,
            'tc': dict(init=args.tc_init, lam=float(args.tc_lam),
                       S=kinfo_g.get('tc', {}).get('S'), lamS=kinfo_g.get('tc', {}).get('lamS')),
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
        'kernel': {'global': args.kernel_global, 'patch': args.kernel_patch, 'df_init': args.df_init},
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
