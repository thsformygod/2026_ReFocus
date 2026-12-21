#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_m4_energy.py — Task16 棒 1 · M4 差分基线能量核（独立新核；`fast_score` 模板原文一行不碰）

公式（M4 = Task14/dev/eval_peak_metric.py 的 Σ_峰 (max_ps − min_ps)，任务书 §6 第 1 条定案的搜索适配）：

    E(xcf_avg) = Σ_峰 [ max_ps(峰, xcf_avg) − min_ps_ref(峰) ]

    · CTF 峰带结构（峰谷区间 / 峰位 / ±15% 峰顶窗）只依赖 df 与光学参数（解析式，
      与数据无关）——核构造时**一次算好、搜索中复用**。
    · min_ps_ref = 峰谷区间内**参考谱**的最小值（固定基线，一次估计、搜索中复用；
      参考谱默认 = 未对齐帧平均的 XCF 谱，与 auto_df 同源）。
    · max_ps = 当前位移假设下 1D 旋转平均谱在「峰位 ±15%×(峰谷区间宽)」窗内的均值
      （窗宽口径 = Task14 compute_peak_ccs_v06 的 w = max(1, round(0.15*(hi−lo)))）。

与增益型 Σnps·CTF² 的本质区别（任务书红线，R6）：
    能量是 (谱 − 基线) 的**带内差分**——只取 CTF 峰顶带的谱均值对固定基线之差，
    不乘 CTF 权重、不含谷区增益、无跨带整谱求和项。

drop-in 兼容：`M4Scorer.fast_score(xcf_avg)` 与模板 `FastCTFScorer.fast_score` 签名
完全一致（输入 XCF 域 rfft2 平均/总和 (cxH,cxX) complex，输出标量，越大越好），
`parabola_scan_opt` 原样可用。输入是总和还是平均不影响 argmax（单调缩放），
固定基线为常数项，不影响抛物线拟合顶点位置。

df 来源（棒 1 定案，理由见 ../RELAY.md）：
    global 步 = auto_df（与 template 核同源，避免帧内自搜的开销与不稳）；
    patch 步 = 继承 global df（patch 谱 SNR 低，帧内自搜不稳；beff 核同款先例）。

径向分箱与峰带检测与模板 `FastCTFScorer` 逐行同构（200 bins，[0.005,0.48]，
峰带裁剪到 [1/150, 1/4] Å⁻¹），保证与 fast_score 的谱口径可比。
"""
import numpy as np

# ── 与模板 FastCTFScorer 一致的分箱/频带常数 ──
NBINS_FIXED = 200
F_START, F_END = 0.005, 0.48
F_LO_DEFAULT = 1.0 / 150.0      # 150 Å
F_HI_DEFAULT = 1.0 / 4.0        # 4 Å（XCF 域 2.0 Å/px 的 Nyquist）
PEAK_WIN_FRAC = 0.15            # 峰顶窗半宽比例（Task14 M4 口径）

# ── 棒 5（PART 2 §6.1）基线模式模块级默认：'ref' = 棒 2 正式行为逐位不变 ──
BASELINE_MODE = 'ref'
SELF_GAMMA = 1.10               # self 模式过扣除系数（预注册冻结，lab S>0 约束下最优）


def _wavelength(kv):
    av = kv * 1e3
    return 12.2643247 / np.sqrt(av + av**2 * 0.978466e-6)


class M4Scorer:
    """M4 差分基线能量核。构造一次（df + 参考谱固定），搜索中只调 fast_score。"""

    def __init__(self, df, cxH, cxX, pixel_a, kv=300.0, cs_mm=2.7, amp_w=0.07,
                 bfactor=150.0, ref_xcf_avg=None, tag='', log=None,
                 baseline_mode=None, self_gamma=None):
        self.df = float(df)
        self.pixel_a = pixel_a
        self.bfactor = float(bfactor)
        self.cxH, self.cxX = int(cxH), int(cxX)
        self.tag = tag
        # 棒 5 PART 2 §6.1：baseline_mode='self' ⇒ 基线 = γ×当前假设谱全带最小
        self.baseline_mode = str(baseline_mode) if baseline_mode else BASELINE_MODE
        self.self_gamma = float(self_gamma) if self_gamma is not None else float(SELF_GAMMA)
        self.stats = dict(calls=0, bad=0, n_peaks=0, ref_min=[], baseline_mode=self.baseline_mode)

        # ── 1. 径向 bin 预计算（与 FastCTFScorer 逐行同构）──
        xW = (self.cxX - 1) * 2
        fx = np.arange(self.cxX, dtype=np.float64) / (xW * pixel_a)
        fy = np.zeros(self.cxH, dtype=np.float64)
        half = self.cxH // 2
        fy[:half] = np.arange(half) / (self.cxH * pixel_a)
        fy[half:] = (np.arange(half, self.cxH) - self.cxH) / (self.cxH * pixel_a)
        FY, FX = np.meshgrid(fy, fx, indexing='ij')
        self._dist = np.sqrt(FX**2 + FY**2).ravel()

        bins = np.linspace(F_START, F_END, NBINS_FIXED)
        self._freqs = 0.5 * (bins[:-1] + bins[1:])
        self._bin_idx = np.clip(np.digitize(self._dist, bins) - 1, 0, NBINS_FIXED - 2).astype(np.int32)
        self._counts = np.bincount(self._bin_idx, minlength=NBINS_FIXED - 1).astype(np.float64)

        # ── 2. CTF²@df + 峰带检测（与 FastCTFScorer 同构：零点→过滤→峰区间→峰位）──
        lam = _wavelength(kv)
        cs_A = cs_mm * 1e7
        w1 = np.sqrt(1.0 - amp_w**2)
        k2 = self._freqs ** 2
        chi = np.pi * lam * k2 * (self.df - 0.5 * cs_A * lam**2 * k2)
        ctf = w1 * np.sin(chi) - amp_w * np.cos(chi)
        ctf2 = ctf ** 2
        if self.bfactor > 0:
            ctf2 *= np.exp(-self.bfactor / 4.0 * k2)
        self._ctf2 = ctf2
        cmax = float(np.max(ctf2))

        zeros = [0]
        for i in range(1, len(self._freqs) - 1):
            if ctf2[i] < ctf2[i-1] and ctf2[i] < ctf2[i+1] and ctf2[i] < 0.15 * cmax:
                zeros.append(i)
        zeros.append(len(self._freqs) - 1)
        filt = [zeros[0]]
        for z in zeros[1:]:
            if z - filt[-1] >= 3:
                filt.append(z)

        lo_bound = int(np.searchsorted(self._freqs, F_LO_DEFAULT))
        hi_bound = int(np.searchsorted(self._freqs, F_HI_DEFAULT))
        bands = []
        for zi in range(len(filt) - 1):
            lo = max(filt[zi], lo_bound)
            hi = min(filt[zi+1], hi_bound)
            if hi - lo < 4:
                continue
            p_idx = lo + int(np.argmax(ctf2[lo:hi+1]))
            if ctf2[p_idx] < 0.05 * cmax:
                continue
            bands.append((lo, hi, p_idx))

        # ── 3. 峰顶窗切片 + 固定参考基线（一次估计）──
        self._bands = []
        if ref_xcf_avg is not None:
            ref_nps = self._radial_nps(ref_xcf_avg)
        else:
            ref_nps = None
        for (lo, hi, p_idx) in bands:
            w = max(1, int(round(PEAK_WIN_FRAC * (hi - lo))))
            wl = max(lo, p_idx - w)
            wh = min(hi - 1, p_idx + w)
            if wh < wl:
                continue
            if ref_nps is not None:
                mref = float(np.min(ref_nps[lo:hi+1]))   # M4 的 min_ps（带内最小）
            else:
                mref = 0.0
                self.stats['bad'] += 1
            self._bands.append(dict(lo=lo, hi=hi, peak_idx=p_idx, wl=wl, wh=wh,
                                    min_ps_ref=mref, npix=int(self._counts[wl:wh+1].sum()),
                                    peak_freq=float(self._freqs[p_idx])))
        self.stats['n_peaks'] = len(self._bands)
        self.stats['ref_min'] = [b['min_ps_ref'] for b in self._bands]
        if log is not None:
            log(f"   [kernel] m4  df={self.df:.1f}  n_bands={len(self._bands)} "
                f"freqs=[{self._bands[0]['peak_freq']:.4f}..{self._bands[-1]['peak_freq']:.4f}]"
                f" (b-factor {self.bfactor:.0f}, win±{PEAK_WIN_FRAC:.2f}, ref={'mean(xf)' if ref_nps is not None else 'NONE'})"
                if self._bands else
                f"   [kernel] m4  df={self.df:.1f}  n_bands=0  !! 无峰带，能量恒 0（搜索将不动作）")

    # ── 谱计算（与模板 fast_score 第 1–2 步同构：float32 平方和 → float64 → bincount）──
    def _radial_nps(self, xcf_avg):
        ps2d = (xcf_avg.real * xcf_avg.real + xcf_avg.imag * xcf_avg.imag).astype(np.float64).ravel()
        sums = np.bincount(self._bin_idx, weights=ps2d, minlength=len(self._counts))
        return np.divide(sums, self._counts, out=np.zeros_like(sums), where=self._counts > 0)

    def fast_score(self, xcf_avg):
        """E = Σ_峰 (峰顶窗谱均值 − 基线)。峰带 0 个 ⇒ 恒 0（搜索不动作，记 bad）。
        基线：ref = min_ps_ref（固定，棒 2 逐位）；self = γ×当前谱全带最小（棒 5 PART 2）。"""
        self.stats['calls'] += 1
        if not self._bands:
            self.stats['bad'] += 1
            return 0.0
        nps = self._radial_nps(xcf_avg)
        e = 0.0
        if self.baseline_mode == 'self':
            g = self.self_gamma
            for b in self._bands:
                e += float(nps[b['wl']:b['wh'] + 1].mean()) \
                     - g * float(nps[b['lo']:b['hi'] + 1].min())
        else:
            for b in self._bands:
                e += float(nps[b['wl']:b['wh'] + 1].mean()) - b['min_ps_ref']
        return e

    # ── 诊断：当前假设下的逐峰分解（不进搜索路径，闭环/调试用）──
    def band_decompose(self, xcf_avg):
        nps = self._radial_nps(xcf_avg)
        return [dict(peak_freq=b['peak_freq'],
                     max_ps=float(nps[b['wl']:b['wh'] + 1].mean()),
                     min_ps_ref=b['min_ps_ref'],
                     contrib=float(nps[b['wl']:b['wh'] + 1].mean()) - b['min_ps_ref'])
                for b in self._bands]


def selftest():
    """秒级自检：合成谱上验证 (a) 峰带结构解析正确 (b) 对齐↑ ⇒ E↑ (c) 符号/量纲。"""
    kv, cs, amp, B = 300.0, 2.7, 0.07, 150.0
    px = 2.0                       # XCF 域 2.0 Å/px
    cxH, cxX = 128, 65             # 128×128 图的 rfft2
    df = 15000.0

    # 合成干净"图像"谱：以 CTF² 为骨架的 1D 谱 → 映射回 2D 频率网格
    xW = (cxX - 1) * 2
    fx = np.arange(cxX) / (xW * px)
    fy = np.fft.fftfreq(cxH, d=px)
    FY, FX = np.meshgrid(fy, fx, indexing='ij')
    dist = np.sqrt(FX**2 + FY**2)
    lam = _wavelength(kv)
    k2 = dist**2
    chi = np.pi * lam * k2 * (df - 0.5 * cs * 1e7 * lam**2 * k2)
    ctf2 = (np.sqrt(1 - amp**2) * np.sin(chi) - amp * np.cos(chi))**2 * np.exp(-B / 4 * k2)

    rng = np.random.default_rng(0)
    def make_avg(shift_pix=0.0, noise=0.05):
        """模拟'对齐好坏'：shift 越大峰越糊（高斯模糊 ctf2 结构）。"""
        blur = np.exp(-0.5 * (shift_pix / 1.5)**2)          # 对齐质量因子
        spec2d = ctf2 * blur + noise
        # 造一个复数 XCF，其 |F|² ≈ spec2d
        ph = np.exp(2j * np.pi * rng.random((cxH, cxX)))
        return (np.sqrt(spec2d) * ph).astype(np.complex64)

    ref = make_avg(shift_pix=3.0)      # 参考谱 = 较差对齐（未对齐平均的替身）
    m4 = M4Scorer(df, cxH, cxX, px, kv=kv, cs_mm=cs, amp_w=amp, bfactor=B,
                  ref_xcf_avg=ref, tag='selftest')
    assert m4.stats['n_peaks'] >= 3, f"峰带数 {m4.stats['n_peaks']} < 3"

    e_good = m4.fast_score(make_avg(shift_pix=0.0))
    e_bad = m4.fast_score(make_avg(shift_pix=3.0))
    e_worse = m4.fast_score(make_avg(shift_pix=6.0))
    print(f"n_bands={m4.stats['n_peaks']}  E(good)={e_good:.4g}  E(bad)={e_bad:.4g}  E(worse)={e_worse:.4g}")
    assert e_good > e_bad > e_worse, "单调性失败：对齐变好能量应升高"
    # 能量只依赖 |F|²：整谱乘随机相位因子 ⇒ E 逐位不变（搜索中 PhaseShifter 即此操作）
    x = make_avg(0.0)
    ph = np.exp(2j * np.pi * rng.random((cxH, cxX))).astype(np.complex64)
    assert abs(m4.fast_score(x * ph) - m4.fast_score(x)) < 1e-5 * max(1.0, abs(e_good))
    # 固定基线为常数项：min_ps_ref 与参考谱带内最小一致（M4 口径）
    ref_nps = m4._radial_nps(ref)
    for b in m4._bands:
        assert abs(b['min_ps_ref'] - ref_nps[b['lo']:b['hi']+1].min()) < 1e-12
    print("m4 selftest PASS: 峰带结构 OK / 能量单调 OK / 相位不变性 OK / 基线=M4带内最小 OK")

    # ── 棒 5 PART 2 §6.1：基线模式自检 ──
    # (a) ref 模式逐位 = 棒 2 公式（固定基线）
    m4_ref = M4Scorer(df, cxH, cxX, px, kv=kv, cs_mm=cs, amp_w=amp, bfactor=B,
                      ref_xcf_avg=ref, tag='ref', baseline_mode='ref')
    xa = make_avg(shift_pix=1.2)
    e_manual = 0.0
    nps_a = m4_ref._radial_nps(xa)
    for b in m4_ref._bands:
        e_manual += float(nps_a[b['wl']:b['wh'] + 1].mean()) - b['min_ps_ref']
    assert abs(m4_ref.fast_score(xa) - e_manual) < 1e-12 * max(1.0, abs(e_manual)), "ref 逐位失败"
    # (b) self 模式 = γ×当前谱全带最小
    m4_self = M4Scorer(df, cxH, cxX, px, kv=kv, cs_mm=cs, amp_w=amp, bfactor=B,
                       ref_xcf_avg=ref, tag='self', baseline_mode='self', self_gamma=1.10)
    e_manual2 = 0.0
    for b in m4_self._bands:
        e_manual2 += float(nps_a[b['wl']:b['wh'] + 1].mean()) \
                     - 1.10 * float(nps_a[b['lo']:b['hi'] + 1].min())
    assert abs(m4_self.fast_score(xa) - e_manual2) < 1e-12 * max(1.0, abs(e_manual2)), "self 公式失败"
    # (c) self 模式下能量单调性保持（对齐好 ⇒ E 高）
    e_s_good = m4_self.fast_score(make_avg(shift_pix=0.0))
    e_s_bad = m4_self.fast_score(make_avg(shift_pix=3.0))
    assert e_s_good > e_s_bad, "self 单调性失败"
    # (d) 峰带结构与模式无关
    assert m4_ref.stats['n_peaks'] == m4_self.stats['n_peaks']
    print(f"baseline-mode selftest PASS: ref 逐位={e_manual:.4g}  self={e_manual2:.4g}  "
          f"self 单调 OK (good={e_s_good:.4g} > bad={e_s_bad:.4g})  gamma={m4_self.self_gamma}")


if __name__ == '__main__':
    selftest()
