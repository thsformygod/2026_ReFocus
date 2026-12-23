#!/usr/bin/env python3
"""_beff_core.py — Task01 口径 **−B_eff** 评分核（作为 P23 搜索目标）

drop-in 兼容模板 `FastCTFScorer.fast_score(xcf_avg)`：调用处一行不用改，
`parabola_scan_opt` 原样保留（它做 argmax ⇒ 本核返回 `−B_eff`，"越负越差"）。

与 Task01 的一致性（逐条对应 `Task01/lib/mpscore.py`）
------------------------------------------------------
· 径向功率谱      ：rfft2 网格上按 (k,θ) 双指标**一次 bincount** 出 nsec 条角向谱
                    —— 等价 Task01 `mpscore.sector_power`（本核 nbins 默认 3200，
                    与 Task01 README §9「3200 bins 径向平均」一致）。
· 逐扇区 df       ：每扇区各自 `scan_df`（光滑 Chebyshev 基线 + CTF² 残差最小化），
                    离群扇区回落中位数 —— 等价 Task01 `mpscore.sector_dfs`。
· 局部 CTF 匹配   ：窗宽 = 1 个 Thon 周期（在 k² 轴上），窗内取 T̃ = T − ⟨T⟩_窗
                    （局部去基线，不用任何插值假设），â = ⟨P·T̃⟩/⟨T̃²⟩，
                    â_se 由**显式残差** / (n−2) 给出 —— 等价 `local_matched`。
· 斜率            ：B_eff = −2·d ln â/d(k²)，加权线性拟合，权重 â/â_se，
                    样本过滤 a>0、B_ex>0、z≥z_min —— 等价 `score`。
· 12 扇区样本**并起来**交给同一个拟合 —— 等价 `local_matched_2d`。

与 Task01 的**有意差异**（如实声明，写进报告）
--------------------------------------------
① 本核作用在 **XCF 域**的 rfft2 谱上（模板 --search-pixel-size 2.0 Å ⇒ 2.0 Å/px，
   Nyquist 0.25 Å⁻¹，分析带 = Task01 默认 [1/150, 0.25]），不是最终图像的谱。
② 窗内统计用**前缀和**实现（O(nbins) 而非逐窗 fancy-index）。数学上同一公式，
   `_smoke_beff.py` 里有 vs「逐窗显式残差」逐窗对拍。
③ 非物理结果（B_eff ≤ 0 / 拟合失败）时的处理由 `guard` 决定：
   Task01 `score` 返回 NaN；把 NaN/负值直接喂给 argmax 会让搜索**主动追**非物理解
   （`score = −B_eff > 0`）—— 这正是棒 1 记录的 patch 级病，本核给三种处置。
④ CTF² 不含 B 因子包络（Task01 口径 B=0；模板 `FastCTFScorer` 乘 exp(−B/4·k²)）。
"""

# ═══════════════════════════════════════════════════════════════════════════
# ★★★【先不要用】B_eff 评分核 已封存（2026-09-24，老大决定）★★★
#
#   停用对象：本文件里的 `BEffKernel`（Task01 口径 −B_eff）。**请勿启用。**
#
#   原因：一个项目内**同时存在两个 `fast_score`**，同名而语义完全不同，已在讨论中
#   造成误读 ——
#     · `FastCTFScorer.fast_score` = 径向功率谱 nps(r) × CTF²(r) 的峰带积分  ← **默认核**
#     · `BEffKernel.fast_score`    = `−B_eff`（log 振幅 vs k² 的加权拟合斜率）  ← **本核，封存**
#   为避免误用，先行封存；后续是否解封由老大定，不由 agent 自行决定。
#
#   封存方式（可逆，**源码一字未删**）：
#     · 原类改名为 `_BEffKernel_SEALED`（紧随其后，完整保留，供审计与日后解封）
#     · 公开名 `BEffKernel` 换成**守卫桩**：一旦被实例化立即 `SystemExit` 并打印本文
#   影响面：`--kernel-global beff` / `--kernel-patch beff` 会**立刻明确报错**（不再静默出结果）；
#           默认核 `--kernel template` 及 `scan_df_single` / `RadialGrid` / `KW_BAND` **逐位不变**。
#   解封：把 `class _BEffKernel_SEALED:` 改回 `class BEffKernel:`，并删掉守卫桩。
#   改前备份：`Task09/out/_frozen_backup/_beff_core.py.orig_Template_p23_v08`
#             （md5 `541f72b1dfeab62604359439bb47ff6e`，20626 B，与本目录改前逐字节相同）
#
#   ⚠ 与本目录 `README.md` 的冲突（**如实记，不隐去**）：`codes/README.md` 把
#     `--kernel-global beff` 列为 global 层**推荐核**（Task02 棒 4/5 结论）。
#     封存后该推荐**失效**。若要重开这条线，须先解封并重新验收。
# ═══════════════════════════════════════════════════════════════════════════
import numpy as np

K_LO_DEF = 1.0 / 150.0        # 0.00667 Å⁻¹
K_HI_DEF = 0.25               # Å⁻¹


def wavelength_A(kv):
    av = kv * 1e3
    return 12.2643247 / np.sqrt(av + av ** 2 * 0.978466e-6)


def ctf2_of_k(k, df_A, kv=300.0, cs_mm=2.7, amp=0.07):
    """Task01 `pscore.ctf2_of_k`（B=0）。"""
    lam = wavelength_A(kv)
    cs = cs_mm * 1e7
    k2 = np.asarray(k, dtype=np.float64) ** 2
    chi = np.pi * lam * k2 * (df_A - 0.5 * cs * lam ** 2 * k2)
    w1 = np.sqrt(max(1.0 - amp ** 2, 0.0))
    ctf = w1 * np.sin(chi) - amp * np.cos(chi)
    return ctf ** 2


def _cheb(x, n):
    x = np.clip(x, -1.0, 1.0)
    cols = [np.ones_like(x)]
    if n >= 1:
        cols.append(x.copy())
    for i in range(2, n + 1):
        cols.append(2 * x * cols[-1] - cols[-2])
    return np.stack(cols[:n + 1], axis=1)


def smooth_design(k, k_lo, k_hi, n_b=4, n_a=2):
    xb = 2 * (np.log(k) - np.log(k_lo)) / (np.log(k_hi) - np.log(k_lo)) - 1
    xa = 2 * (k ** 2 - k_lo ** 2) / (k_hi ** 2 - k_lo ** 2) - 1
    return _cheb(xb, n_b), _cheb(xa, n_a)


def scan_df(k, P, k_lo, k_hi, kv, cs, amp, df_min=1500., df_max=60000.,
            df_step=250., n_b=4, n_a=2, refine=2):
    """Task01 `mpscore.scan_df` 逐行等价（只把 cfg 拆成 kv/cs/amp 三个参数）。"""
    m = (k >= k_lo) & (k <= k_hi) & np.isfinite(P) & (P > 0)
    kk, pp = np.asarray(k)[m], np.asarray(P)[m]
    if kk.size < 8:
        return float('nan'), float('nan')
    PhiB, PhiA = smooth_design(kk, k_lo, k_hi, n_b, n_a)
    w = 1.0 / pp

    def relres(df):
        T = ctf2_of_k(kk, df, kv=kv, cs_mm=cs, amp=amp)
        M = np.concatenate([PhiB, PhiA * T[:, None]], axis=1)
        sol, *_ = np.linalg.lstsq(M * w[:, None], pp * w, rcond=None)
        rr = (pp - M @ sol) * w
        return float((rr ** 2).mean())

    dfs = np.arange(df_min, df_max + df_step, df_step)
    res = np.array([relres(d) for d in dfs])
    best = float(dfs[int(np.argmin(res))]); cur = float(res.min())
    for it in range(refine):
        step = df_step if it == 0 else df_step / 20.0
        for d in np.linspace(best - step, best + step, 41):
            if d <= 0:
                continue
            v = relres(d)
            if v < cur:
                cur, best = v, float(d)
    return best, cur


def n_rings(k_lo, k_hi, df, kv):
    return (k_hi ** 2 - k_lo ** 2) * (wavelength_A(kv) * df)


def KW_BAND(cfg):
    """从配置字典取分析带（缺省 = Task01 默认 [1/150, 0.25] Å⁻¹）。"""
    if cfg and cfg.get('band'):
        b = cfg['band']
        return (float(b[0]), float(b[1]))
    return (K_LO_DEF, K_HI_DEF)


def pow2_flat(z):
    """|z|² 拉平成一维 float64。

    【棒 5 改动】写法与模板核 `FastCTFScorer.fast_score` 的第 1 步
    `(re*re + im*im).astype(np.float64).ravel()` **完全一致**：
    先在 float32 上乘、再一次性提升 float64。
    原实现 `re.astype(f64)**2 + im.astype(f64)**2` 会多出两趟 8 字节大数组的
    读+写（10655 的 4.9 M 频谱点上单次调用约多 12 ms，见 `out/棒05_report.md` §6），
    而 `re²+im²` 是纯正项求和、**不存在相消**，float32 相对误差 ~6e-8
    ⇒ 对 `B_eff` 的相对影响 ~1e-6（`_smoke_beff.py --only A` 对拍仍 PASS）。
    """
    return (z.real * z.real + z.imag * z.imag).astype(np.float64).ravel()


def scan_df_single(cxH, cxX, pixel_a, avg_spectrum, kv, cs, amp,
                   band=(K_LO_DEF, K_HI_DEF), nbins=3200, bin_mode='k', nsec=1):
    """整谱**单值** df（Task01 `scan_df` on 径向谱，3200 bins）。供 template 核做
    `--df-init scan` 对照用（模板 `FastCTFScorer` 只接受标量 df）。"""
    g = RadialGrid(cxH, cxX, pixel_a, band=band, nbins=nbins, bin_mode=bin_mode, nsec=nsec)
    ps = pow2_flat(avg_spectrum)
    k, P = g.full_radial(ps)
    df, _ = scan_df(k, P, band[0], band[1], kv, cs, amp)
    return df


# ═══════════════════════════════════════════════════════════════
# RadialGrid —— rfft2 网格 → (bin, sector) 索引；两个径向谱出口
# ═══════════════════════════════════════════════════════════════
class RadialGrid:
    __slots__ = ['cxH', 'cxX', 'pixel_a', 'klo', 'khi', 'nbins', 'bin_mode', 'nsec',
                 'sec', 'binidx', 'kc', 'kc2', 'edge_k', 'cnt', 'secbin', 'n2d']

    def __init__(self, cxH, cxX, pixel_a, band=(K_LO_DEF, K_HI_DEF),
                 nbins=3200, bin_mode='k', nsec=12):
        self.cxH, self.cxX, self.pixel_a = int(cxH), int(cxX), float(pixel_a)
        self.klo, self.khi = float(band[0]), float(band[1])
        self.nbins, self.bin_mode, self.nsec = int(nbins), bin_mode, int(nsec)
        xW = (self.cxX - 1) * 2
        fy = np.fft.fftfreq(self.cxH, d=self.pixel_a)[:, None]
        fx = np.fft.rfftfreq(xW, d=self.pixel_a)[None, :]
        FY, FX = np.meshgrid(fy.ravel(), fx.ravel(), indexing='ij')
        K = np.sqrt(FX ** 2 + FY ** 2)
        K2 = FX ** 2 + FY ** 2
        TH = np.arctan2(FY, FX) % np.pi          # |F|² 中心对称 ⇒ θ ∈ [0,π)
        del FX, FY
        self.sec = np.minimum((TH / np.pi * self.nsec).astype(np.int32),
                              self.nsec - 1).ravel()
        del TH
        if bin_mode == 'k2':
            e = np.linspace(self.klo ** 2, self.khi ** 2, self.nbins + 1)
            self.binidx = np.clip(np.digitize(K2.ravel(), e) - 1, 0,
                                  self.nbins - 1).astype(np.int32)
            kc2 = 0.5 * (e[:-1] + e[1:])
            self.edge_k = np.sqrt(e)
            self.kc = np.sqrt(kc2)
        elif bin_mode == 'k':
            e = np.linspace(self.klo, self.khi, self.nbins + 1)
            self.binidx = np.clip(np.digitize(K.ravel(), e) - 1, 0,
                                  self.nbins - 1).astype(np.int32)
            self.kc = 0.5 * (e[:-1] + e[1:])
            kc2 = self.kc ** 2
            self.edge_k = e
        else:
            raise ValueError(bin_mode)
        self.kc = np.asarray(self.kc, dtype=np.float64)
        self.kc2 = np.asarray(kc2, dtype=np.float64)
        self.n2d = int(K.size)
        del K, K2
        self.secbin = (self.sec.astype(np.int64) * self.nbins +
                       self.binidx).astype(np.int64)
        self.cnt = np.bincount(self.secbin, minlength=self.nsec * self.nbins
                               ).reshape(self.nsec, self.nbins).astype(np.float64)

    def sector_radial(self, ps_flat):
        """每扇区 P 为该环带 2D |F|² 的均值（空环带置 0）。"""
        s = np.bincount(self.secbin, weights=ps_flat,
                        minlength=self.nsec * self.nbins).reshape(self.nsec, self.nbins)
        return np.divide(s, self.cnt, out=np.zeros_like(s), where=self.cnt > 0)

    def full_radial(self, ps_flat):
        """整谱单值径向谱（供单值 df 扫描用）。"""
        b = np.bincount(self.binidx, weights=ps_flat, minlength=self.nbins)
        c = np.bincount(self.binidx, minlength=self.nbins).astype(np.float64)
        good = c > 0
        return self.kc[good], np.divide(b, c, out=np.zeros_like(b), where=good)[good]


# ═══════════════════════════════════════════════════════════════
# BEffKernel ——【先不要用】已封存，见文件头停用声明
# ═══════════════════════════════════════════════════════════════
class BEffKernel:
    """【先不要用】B_eff 评分核已封存（2026-09-24）。

    本类是**守卫桩**，不实现任何评分：一旦被实例化立即报错退出。
    原实现完整保留在下方 `_BEffKernel_SEALED`（未删除），供审计与日后解封。
    **默认核请用 `FastCTFScorer`**（`--kernel template`，= 径向功率谱 × CTF² 峰带积分）。
    """

    def __init__(self, *args, **kwargs):
        raise SystemExit(
            '\n[先不要用] B_eff 评分核已封存（2026-09-24）。\n'
            '  本项目的默认评分核是 FastCTFScorer：--kernel template（径向功率谱 × CTF²）。\n'
            '  你传了 --kernel beff / --kernel-global beff / --kernel-patch beff。\n'
            '  解封步骤见 codes/_beff_core.py 文件头的停用声明；'
            '改前备份在 Task09/out/_frozen_backup/。\n'
        )


class _BEffKernel_SEALED:
    """【封存·原实现】−B_eff 评分核。构造时确定 (dims, band, nbins, nsec) 与**每扇区 df**；
    dfs 未给时用 `init_df_from_avg` 从一张平均谱扫出来（Task01 `sector_dfs` 口径）。"""

    def __init__(self, cxH, cxX, pixel_a, kv, cs_mm, amp=0.07,
                 band=(K_LO_DEF, K_HI_DEF), nbins=3200, bin_mode='k', nsec=12,
                 n_period=1.0, step_frac=0.25, z_min=2.0, min_pts=6,
                 min_Tvar_frac=0.02, guard='bad', guard_val=-1.0e3,
                 dfs=None, df=None, tag=''):
        self.tag = tag
        self.kv, self.cs, self.amp = float(kv), float(cs_mm), float(amp)
        self.n_period, self.step_frac = float(n_period), float(step_frac)
        self.z_min, self.min_pts = float(z_min), int(min_pts)
        self.min_Tvar_frac = float(min_Tvar_frac)
        self.band = (float(band[0]), float(band[1]))
        self.guard, self.guard_val = guard, float(guard_val)
        self.grid = RadialGrid(cxH, cxX, pixel_a, band=self.band,
                               nbins=nbins, bin_mode=bin_mode, nsec=nsec)
        self.pixel_a = float(pixel_a)
        self.dfs = None
        self.df_source = None
        self.df_info = {}
        self.stats = dict(calls=0, bad=0, neg=0, nwin_tot=0, nwin_use=0)
        self._win_ready = False
        if dfs is not None:
            d = np.asarray(dfs, dtype=np.float64).ravel()
            self.dfs = np.full(self.grid.nsec, float(d[0])) if d.size == 1 else d.copy()
            self.df_source = 'given'
        elif df is not None:
            self.dfs = np.full(self.grid.nsec, float(df))
            self.df_source = 'given'
        if self.dfs is not None:
            self._build_windows()

    # ── df：逐扇区 scan_df（Task01 sector_dfs 口径）──
    def init_df_from_avg(self, avg_spectrum, min_pix=120):
        ps = pow2_flat(avg_spectrum)
        P = self.grid.sector_radial(ps)
        kc = self.grid.kc
        klo, khi = self.band
        dfs = np.full(self.grid.nsec, np.nan)
        npts = np.zeros(self.grid.nsec, int)
        for s in range(self.grid.nsec):
            g = (self.grid.cnt[s] > 0) & (kc >= klo) & (kc <= khi)
            npts[s] = int(g.sum())
            if npts[s] < min_pix:
                continue
            try:
                dfs[s], _ = scan_df(kc[g], P[s][g], klo, khi, self.kv, self.cs, self.amp,
                                    df_step=500., refine=1)
            except Exception:
                dfs[s] = np.nan
        ok = np.isfinite(dfs)
        med = float(np.median(dfs[ok])) if ok.any() else 10000.0
        if not np.isfinite(med) or med <= 0:
            med = 10000.0
        bad = (~ok) | (np.abs(dfs - med) > 0.45 * med)
        dfs[bad] = med
        self.dfs = dfs
        self.df_source = 'sector_scan_df'
        self.df_info = dict(df_med=med, n_replaced=int(bad.sum()),
                            all_dfs=[float(x) for x in dfs],
                            npix=[int(x) for x in npts])
        self._build_windows()
        return self.dfs

    # ── 预计算：窗边界（**逐扇区各自的 Thon 周期**，与 Task01 完全一致；
    #             bin 单调 ⇒ 每个窗是连续区间 ⇒ 前缀和可实现）──
    def _build_windows(self):
        g = self.grid
        klo2, khi2 = self.band[0] ** 2, self.band[1] ** 2
        valid = g.cnt > 0
        nvalid = valid.astype(np.float64)        # ★ 数据点是「径向谱的 bin」，不是 2D 样本：
        self._T = np.empty((g.nsec, g.nbins), np.float64)   #   n = 窗内**有效 bin 数**（=Task01 npts）
        S, I0, I1, KC, NN, ST, ST2 = [], [], [], [], [], [], []
        nwin_raw = 0
        for s in range(g.nsec):
            T = ctf2_of_k(g.kc, self.dfs[s], kv=self.kv, cs_mm=self.cs, amp=self.amp)
            T = np.where(valid[s], T, 0.0)
            self._T[s] = T
            cT = np.concatenate([[0.0], np.cumsum(T)])
            cT2 = np.concatenate([[0.0], np.cumsum(T * T)])
            cN = np.concatenate([[0.0], np.cumsum(nvalid[s])])
            hs = 0.5 * self.n_period / (wavelength_A(self.kv) * self.dfs[s])
            if not (khi2 - klo2 > 2 * hs):
                cs = np.array([0.5 * (klo2 + khi2)])
            else:
                cs = np.arange(klo2 + hs, khi2 - hs + 1e-15,
                               max(hs * self.step_frac, 1e-9))
            i0 = np.searchsorted(g.kc2, cs - hs, side='left')
            i1 = np.searchsorted(g.kc2, cs + hs, side='right')
            n = (cN[i1] - cN[i0]).astype(np.int64)
            nwin_raw += len(cs)                     # Task01：窗先全部生成，再按 n<min_pts 跳过
            keep = n >= self.min_pts
            m = int(keep.sum())
            S.append(np.full(m, s, np.int64)); I0.append(i0[keep]); I1.append(i1[keep])
            KC.append(np.sqrt(cs[keep])); NN.append(n[keep])
            ST.append(cT[i1[keep]] - cT[i0[keep]]); ST2.append(cT2[i1[keep]] - cT2[i0[keep]])
        nwin = int(sum(len(x) for x in S))
        cat = lambda L: (np.concatenate(L) if L else np.zeros(0))
        self._W = dict(s=cat(S), i0=cat(I0).astype(np.int64), i1=cat(I1).astype(np.int64),
                       kc=cat(KC), n=cat(NN), ST=cat(ST), ST2=cat(ST2),
                       nwin=nwin, nwin_raw=int(nwin_raw))
        self._win_ready = True

    @staticmethod
    def _prefix(P, bs=128):
        """分块前缀和（先块内 cumsum，再累块偏移）。
        P 的谱在 k 上跨 7 个数量级，**朴素全局 cumsum** 的舍入误差会被窗内联立
        （a 的分子是两项大数之差）放大到 ~1e-5（相对）；分块后降到 ~1e-7（见冒烟 A2）。
        返回 (nsec, nbins+1)，[..., k] = 前 k 个元素之和。"""
        nsec, nb = P.shape
        nbp = ((nb + bs - 1) // bs) * bs
        Q = np.zeros((nsec, nbp), np.float64)
        Q[:, :nb] = P
        cin = np.cumsum(Q.reshape(nsec, -1, bs), axis=2)
        blk = cin[:, :, -1]
        off = np.concatenate([np.zeros((nsec, 1)), np.cumsum(blk, axis=1)], axis=1)
        pref = (off[:, :-1, None] + cin).reshape(nsec, nbp)[:, :nb]
        return np.concatenate([np.zeros((nsec, 1)), pref], axis=1)

    # ── 逐窗统计（前缀和；数学 = Task01 local_matched 的窗内统计）──
    def _window_stats(self, ps_flat):
        g = self.grid
        s = np.bincount(g.secbin, weights=ps_flat,
                        minlength=g.nsec * g.nbins).reshape(g.nsec, g.nbins)
        valid = g.cnt > 0
        P = np.divide(s, g.cnt, out=np.zeros_like(s), where=valid)
        P = np.where(valid, P, 0.0)
        T = self._T
        cP = self._prefix(P)
        cP2 = self._prefix(P * P)
        cPT = self._prefix(P * T)
        W = self._W
        ws, i0, i1 = W['s'], W['i0'], W['i1']
        SP = cP[ws, i1] - cP[ws, i0]
        SP2 = cP2[ws, i1] - cP2[ws, i0]
        SPT = cPT[ws, i1] - cPT[ws, i0]
        n = W['n'].astype(np.float64)
        ST, ST2 = W['ST'], W['ST2']
        nz = n > 0
        b = np.divide(SP, n, out=np.zeros_like(SP), where=nz)
        Tbar = np.divide(ST, n, out=np.zeros_like(ST), where=nz)
        Sxx = ST2 - n * Tbar ** 2
        tvar = np.divide(Sxx, n, out=np.zeros_like(Sxx), where=nz)
        tmsq = np.divide(ST2, n, out=np.zeros_like(ST2), where=nz)
        okS = nz & (Sxx > 0) & (tvar >= self.min_Tvar_frac * np.maximum(tmsq, 1e-30))
        a = np.divide(SPT - SP * Tbar, Sxx, out=np.zeros_like(SP), where=okS)
        # ★ SSR = Σ(P − P̄ − aT)²（Task01 的 b̂ 是**局部均值**，不是拟合截距 ⇒
        #   不能用法方程化简；用展开式 V − 2aC2 + a²ΣT²，避开灾难性相消。
        V = SP2 - n * b * b                        # Σ(P−P̄)²
        C2 = SPT - b * ST                          # Σ(P−P̄)T
        SSR = V - 2.0 * a * C2 + a * a * ST2
        SSR = np.maximum(SSR, 0.0)
        s2 = np.maximum(np.divide(SSR, np.maximum(n - 2.0, 1.0),
                                  out=np.zeros_like(SSR), where=nz), 0.0)
        a_se = np.sqrt(np.divide(s2, Sxx, out=np.zeros_like(s2), where=okS))
        B_ex = b - a * Tbar
        z = np.divide(a, a_se, out=np.zeros_like(a), where=(okS & (a_se > 0)))
        return dict(k=W['kc'], a=a, a_se=a_se, B=B_ex, b=b, n=n, z=z, ok=okS,
                    s=W['s'])

    # ── B_eff（Task01 `score` 口径；不做 bootstrap）──
    def beff_raw(self, xcf_avg):
        ps = pow2_flat(xcf_avg)
        out = dict(nwin=int(self._W['n'].size), n_win_tot=self._W['nwin_raw'])
        if out['nwin'] < 4:
            out.update(B_eff=np.nan, n_used=0)
            return out
        W = self._window_stats(ps)
        k_, a_, se_, B_, z_, ok_ = W['k'], W['a'], W['a_se'], W['B'], W['z'], W['ok']
        g0 = ok_ & np.isfinite(a_) & np.isfinite(B_) & (a_ > 0) & np.isfinite(se_) & \
            (se_ > 0) & (B_ > 0)
        g0 &= (k_ >= self.band[0]) & (k_ <= self.band[1]) & (z_ >= self.z_min)
        if g0.sum() < 4:
            g0 = ok_ & np.isfinite(a_) & (a_ > 0) & (B_ > 0) & \
                 (k_ >= self.band[0]) & (k_ <= self.band[1])
            if g0.sum() < 4:
                out.update(B_eff=np.nan, n_used=int(g0.sum()))
                return out
        kk, aa, sse, BB = k_[g0], a_[g0], se_[g0], B_[g0]
        x = kk ** 2
        y = np.log(aa)
        wgt = aa / sse
        wgt = wgt / wgt.mean()
        p = np.polyfit(x, y, 1, w=wgt)
        B_eff = -2.0 * p[0]
        yh = np.polyval(p, x)
        sst = float((wgt * (y - np.average(y, weights=wgt)) ** 2).sum())
        R2 = 1 - float((wgt * (y - yh) ** 2).sum()) / sst if sst > 0 else np.nan
        out.update(B_eff=float(B_eff), n_used=int(g0.sum()), R2=float(R2),
                   eta_mid=float(np.exp(np.median(np.log(np.maximum(aa, 1e-300) /
                                                        np.maximum(BB, 1e-300))))))
        return out

    def fast_score(self, xcf_avg):
        """模板接口：返回 −B_eff（越大越好）。"""
        st = self.stats
        st['calls'] += 1
        r = self.beff_raw(xcf_avg)
        st['nwin_tot'] += r.get('n_win_tot', 0)
        st['nwin_use'] += r.get('n_used', 0)
        B = r.get('B_eff', np.nan)
        if not np.isfinite(B):
            st['bad'] += 1
            return 0.0 if self.guard == 'raw' else self.guard_val
        if B <= 0:
            st['neg'] += 1
            if self.guard == 'raw':
                return -B                       # ← 棒 1 的非物理奖励
            if self.guard == 'clip':
                return 0.0
            return self.guard_val
        return -B
