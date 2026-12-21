#!/usr/bin/env python3
""" 
RefineCPU_P23_v8_ablation_SNR_plus_02_v02_final.py 
P23 optimizer core library [CPU 优化版, 合并优化版]

特性:
1. 使用高分辨率分箱 (~2000 bins) 以获得精确的 CTF 对齐。
2. 内置自动基线扣除，无需外部调用 SNR 更新函数。
3. 代码结构简化，移除冗余的 SNR 逻辑。

API: PhaseShifter, FastCTFScorer, auto_df, parabola_scan_opt, fft_rfft2, fft_irfft2, CTFCalculatorV28
"""

import numpy as np
import time

# ── 多线程 FFT ──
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

# ── CTF / Search defaults ──
KV = 300.0; CS_MM = 2.7; AMP = 0.07; B_FACTOR = 150.0
PIXEL_A = 1.040; INIT_STEP = 1.0; MIN_STEP = 0.3
STALE_LIMIT = 3; MAX_ROUNDS = 12; REL_FREEZE_THRESH = 2e-5
NBINS_FIXED = 200          # 固定 200 bins (P23_nbins_03_v03_tmp)
F_LO_DEFAULT = 1.0/150.0   # 频率下限 150Å
F_HI_DEFAULT = 1.0/4.0     # 频率上限 4Å

def _wavelength(kv):
    av = kv * 1e3
    return 12.2643247 / np.sqrt(av + av**2 * 0.978466e-6)

# ═══════════════════════════════════════════════════════════════
# PhaseShifter — 预计算频率网格
# ═══════════════════════════════════════════════════════════════
class PhaseShifter:
    """预计算 U/V 网格, 避免每帧重复 meshgrid."""
    __slots__ = ['U', 'V', 'Nx', 'Ny', 'cxX', 'cxH']

    def __init__(self, cxX, cxH):
        self.cxX = cxX
        self.cxH = cxH
        self.Nx = (cxX - 1) * 2
        self.Ny = cxH
        u = np.arange(cxX, dtype=np.float32)
        v = np.arange(cxH, dtype=np.float32)
        vf = np.where(v > cxH // 2, v - cxH, v).astype(np.float32)
        self.U, self.V = np.meshgrid(u, vf, indexing='ij')

    def shift(self, xcf, sx, sy):
        fSX = sx * (2.0 * np.pi / self.Nx)
        fSY = sy * (2.0 * np.pi / self.Ny)
        phase = (self.U * fSX + self.V * fSY).astype(np.float32)
        # 优化：直接复数乘法
        e_phase = np.cos(phase).T + 1j * np.sin(phase).T
        return (xcf * e_phase).astype(np.complex64)

# ═══════════════════════════════════════════════════════════════
# CTF Calculator (参数可通过 update_params 覆盖)
# ═══════════════════════════════════════════════════════════════
class CTFCalculatorV28:
    def __init__(self):
        self.params = {
            'voltage_kv': KV,
            'cs_mm': CS_MM,
            'amp_contrast': AMP,
            'pixel_size': PIXEL_A,
            'bfactor_envelope': B_FACTOR,
            'defocus_match_range_freq': [0.0333, 0.25],
            'defocus_search_min': 1000.0,
            'defocus_search_max': 50000.0,
            'defocus_search_step': 50.0,
        }

    def update_params(self, **kw):
        self.params.update(kw)

    def electron_wavelength(self, akv):
        av = akv * 1e3
        return 12.2643247 / np.sqrt(av + av**2 * 0.978466e-6)

    def calculate_ctf_squared(self, freqs, df, B=None):
        akv = self.params['voltage_kv']
        cs_mm = self.params['cs_mm']
        w = self.params['amp_contrast']
        if B is None:
            B = self.params.get('bfactor_envelope', 0.0)
        lam = self.electron_wavelength(akv)
        cs_A = cs_mm * 1e7
        k2 = freqs ** 2
        chi = np.pi * lam * k2 * (df - 0.5 * cs_A * lam**2 * k2)
        w1 = np.sqrt(1.0 - w**2)
        ctf = w1 * np.sin(chi) - w * np.cos(chi)
        ctf2 = ctf ** 2
        if B > 0:
            ctf2 *= np.exp(-B / 4.0 * k2)
        return ctf2

    def extract_xcf_spectrum(self, xcf_avg, pixel_size=1.040):
        """从 XCF 平均提取径向功率谱 (使用高分辨率 bins)"""
        cxH, cxX = xcf_avg.shape
        ps2d = (np.abs(xcf_avg)**2).astype(np.float64)
        xW = (cxX - 1) * 2
        xH = cxH
        pix_A = pixel_size

        fx = np.arange(cxX, dtype=np.float64) / (xW * pix_A)
        fy = np.zeros(cxH, dtype=np.float64)
        half = cxH // 2
        fy[:half] = np.arange(half, dtype=np.float64) / (xH * pix_A)
        fy[half:] = (np.arange(half, cxH, dtype=np.float64) - cxH) / (xH * pix_A)

        FY, FX = np.meshgrid(fy, fx, indexing='ij')
        dist = np.sqrt(FX**2 + FY**2)

        # 固定 200 bins, 频率范围 [30,4]Å
        F_LO = F_LO_DEFAULT; F_HI = F_HI_DEFAULT
        n_bins = NBINS_FIXED
        f_start = 0.005
        f_end = min(0.48, dist.max())
        bins = np.linspace(f_start, f_end, n_bins)

        rad = np.zeros(n_bins - 1)
        for i in range(n_bins - 1):
            m = (dist >= bins[i]) & (dist < bins[i+1])
            if m.sum() > 0:
                rad[i] = ps2d[m].mean()

        freqs = 0.5 * (bins[:-1] + bins[1:])
        freq_min, freq_max = self.params['defocus_match_range_freq']
        rm = (freqs >= freq_min) & (freqs <= freq_max)
        return {'freqs_a': freqs, 'range_mask': rm, 'raw_spectrum': rad, 'success': True}

    def search_defocus(self, exp_data):
        """1D 散焦搜索"""
        freqs_all = exp_data['freqs_a']
        rm = exp_data['range_mask']
        rad = exp_data['raw_spectrum']
        if not np.any(rm):
            return None

        fm = freqs_all[rm]
        sm = rad[rm]
        sm_z = (sm - sm.mean()) / sm.std() if sm.std() > 0 else sm

        df_min = self.params['defocus_search_min']
        df_max = self.params['defocus_search_max']
        df_step = self.params['defocus_search_step']
        B = self.params.get('bfactor_envelope', 0.0)

        df_vals = np.arange(df_min, df_max + df_step, df_step)
        best_cc = -1.0
        best_df = df_min

        for df in df_vals:
            ctf2 = self.calculate_ctf_squared(fm, df, B=B)
            ct_z = (ctf2 - ctf2.mean()) / ctf2.std() if ctf2.std() > 0 else ctf2
            cc = np.corrcoef(sm_z, ct_z)[0, 1]
            if not np.isnan(cc) and cc > best_cc:
                best_cc = cc
                best_df = df

        return {'best_df': best_df, 'best_cc': best_cc}

# ═══════════════════════════════════════════════════════════════
# FastCTFScorer — 清洁版 (高bins + 自动基线扣除)
# ═══════════════════════════════════════════════════════════════
class FastCTFScorer:
    """快速 CTF 评分器。
    整合了高分辨率分箱和自动基线扣除。
    无需调用 update_intrinsic_snr。
    """
    def __init__(self, df, cxH, cxX, pixel_a=PIXEL_A, kv=KV, cs_mm=CS_MM, amp_w=AMP, bfactor=B_FACTOR):
        self.df = df
        self.pixel_a = pixel_a
        self.bfactor = bfactor
        self.cxH = cxH
        self.cxX = cxX

        # ── 1. 径向 bin 预计算 (使用高分辨率逻辑) ──
        xW = (self.cxX - 1) * 2
        fx = np.arange(self.cxX, dtype=np.float64) / (xW * pixel_a)
        fy = np.zeros(self.cxH, dtype=np.float64)
        half = self.cxH // 2
        fy[:half] = np.arange(half) / (self.cxH * pixel_a)
        fy[half:] = (np.arange(half, self.cxH) - self.cxH) / (self.cxH * pixel_a)
        FY, FX = np.meshgrid(fy, fx, indexing='ij')
        self._dist = np.sqrt(FX**2 + FY**2).ravel()

        # 固定 200 bins, 频率范围 [30,4]Å
        F_LO = F_LO_DEFAULT; F_HI = F_HI_DEFAULT
        n_bins = NBINS_FIXED
        f_start, f_end = 0.005, 0.48
        bins = np.linspace(f_start, f_end, n_bins)
        
        self._freqs = 0.5 * (bins[:-1] + bins[1:])
        self._bin_idx = np.clip(np.digitize(self._dist, bins) - 1, 0, n_bins-2).astype(np.int32)
        self._counts = np.bincount(self._bin_idx, minlength=n_bins-1).astype(np.float64)

        # ── 2. 预计算 CTF² + 峰检测 ──
        lam = _wavelength(kv)
        cs_A = cs_mm * 1e7
        w1 = np.sqrt(1.0 - amp_w**2)
        self._k2 = self._freqs ** 2
        chi = np.pi * lam * self._k2 * (df - 0.5 * cs_A * lam**2 * self._k2)
        ctf = w1 * np.sin(chi) - amp_w * np.cos(chi)
        ctf2 = ctf ** 2
        if bfactor > 0:
            ctf2 *= np.exp(-bfactor / 4.0 * self._k2)
        
        self._ctf2 = ctf2
        self._cmax = np.max(ctf2)
        self._f_step = self._freqs[1] - self._freqs[0]

        # ── 峰检测与零点记录 (整合 _mod 逻辑) ──
        zeros = [0]
        for i in range(1, len(self._freqs) - 1):
            # 检测局部极小值作为零点
            if ctf2[i] < ctf2[i-1] and ctf2[i] < ctf2[i+1] and ctf2[i] < 0.15 * self._cmax:
                zeros.append(i)
        zeros.append(len(self._freqs) - 1)

        # 过滤距离过近的零点
        filt = [zeros[0]]
        for z in zeros[1:]:
            if z - filt[-1] >= 3:
                filt.append(z)
        self._zeros = filt

        # 预计算基线扣除所需的索引
        self._vz = np.array([z for z in self._zeros if z > 0])
        self._has_bl = len(self._vz) >= 2
        self._all_idx = np.arange(len(self._freqs))

        # 识别 Peaks (频率范围 [30,4]Å)
        lo_bound = int(np.searchsorted(self._freqs, F_LO_DEFAULT))
        hi_bound = int(np.searchsorted(self._freqs, F_HI_DEFAULT))
        self._peaks = []
        for zi in range(len(filt) - 1):
            lo = max(filt[zi], lo_bound)
            hi = min(filt[zi+1], hi_bound)
            if hi - lo < 4:
                continue
            p_idx = lo + int(np.argmax(self._ctf2[lo:hi+1]))
            if self._ctf2[p_idx] < 0.05 * self._cmax:
                continue
            self._peaks.append({'_lo': lo, '_hi': hi, '_hi_eff': hi, '_peak_idx': p_idx})

        # 权重 W 默认为 1 (不使用 SNR 更新)
        self._W = np.ones_like(self._ctf2)

    def fast_score(self, xcf_avg):
        # 1. compute 2D power spectrum
        ps2d = (xcf_avg.real * xcf_avg.real + xcf_avg.imag * xcf_avg.imag).astype(np.float64).ravel()

        # 2. Radial binning
        sums = np.bincount(self._bin_idx, weights=ps2d, minlength=len(self._counts))
        nps = np.divide(sums, self._counts, out=np.zeros_like(sums), where=self._counts > 0)

        # 3. 自动基线扣除 (来自 _mod 版本)
        if self._has_bl:
            baseline = np.interp(self._all_idx, self._vz, nps[self._vz])
            nps = np.maximum(nps - baseline, 0.0)

        # 4. Final score
        score = 0.0
        for pk in self._peaks:
            lo = pk['_lo']
            hi = pk['_hi_eff']
            score += float(np.sum(nps[lo:hi+1] * self._ctf2[lo:hi+1] * self._W[lo:hi+1])) * self._f_step
            
        return score

# ═══════════════════════════════════════════════════════════════
# auto_df — 真实散焦估计
# ═══════════════════════════════════════════════════════════════
def auto_df(xcf_frames, pixel_a=PIXEL_A, bfactor=B_FACTOR):
    """从 XCF 帧平均自动估计散焦值."""
    avg = np.mean(xcf_frames, axis=0).astype(np.complex64)
    calc = CTFCalculatorV28()
    calc.params['pixel_size'] = pixel_a
    calc.params['bfactor_envelope'] = bfactor
    ed = calc.extract_xcf_spectrum(avg, pixel_size=pixel_a)
    sr = calc.search_defocus(ed)
    return sr['best_df'], sr['best_cc'], ed['raw_spectrum']

# ═══════════════════════════════════════════════════════════════
# parabola_scan_opt — 优化版抛物线扫描
# ═══════════════════════════════════════════════════════════════
def parabola_scan_opt(da, al, xf, sp, k, axis, fs, shifter, pixel_a, oc=None):
    """扫描 4 点 (-cs,-cs/3,+cs/3,+cs), 抛物线拟合极值.
    优化: oc 可传入预计算值, 避免在循环内重复计算基准 shift.
    """
    scores = []
    shifts_test = []
    ox, oy = sp[k, 0], sp[k, 1]
    
    if oc is None:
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
        scores.append(fs.fast_score(current))
        shifts_test.append(d)

    y = np.array(scores)
    x = np.array(shifts_test)
    idx = np.argmax(y)

    # 抛物线拟合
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
        return vertex_x, y[idx], oc
    else:
        return shifts_test[idx], y[idx], oc
