#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p23_phase.py — PhaseAligner 相位层【生产版】（两级金字塔第 1 级）

实现说明：
  · 链级门控 + 链级降级的估计逻辑：
    _chain_gate / PhaseAligner.estimate / wls_fuse / two_stage_peak /
    _window_argmax / pair_estimate —— 模块级域常数改为构造器域参数。
  · whiten_w / pair_cc / _parab 为已验证的白化与亚像素配对件。
  · _wavelength / _ctf2_2d / _freq_grid 为相位项解析件。
  · 域全部经 PhaseAligner(cxX, cxH, xW, pixel_a, df, ...) 构造器参数化——
    多进程/多片并跑下无模块级重绑（同 _freq_grid、同 _ctf2_2d、
    同 64-bin 径向白化、同 F_LO/F_HI 带界、同 REF_GATE=0.5/Q_FLOOR=5.0）。
  · 只保留生产需要的估计路径（gate 模式 + 链级降级）；runavg/legacy
    参考模式、合成实验路径、保守接线不进生产模块。

机制（全部通用常数，禁按数据集/档/uid 分支）：
  CC_ij(δ) = IFFT(conj(xf_i)·xf_j·w(k))，w = CTF²@df / 谷区自估噪声谱（无标签）
  双链：adjacent (j,j+1) + reference (0,j 固定首帧)；WLS 轨迹整定（权重 = 峰质量 Q）
  两级有界窗：粗窗 |δ̂−pred|≤W_COARSE(8px)（贴边扩窗×2 一次）→ 细窗(1px)+对数抛物线
  峰质量 Q：窗内 z-score（纯噪声场窗内极值 ~3.3–3.8 ⇒ Q_FLOOR=5.0 绝对底线）
  链级门控：Q_ref_med < REF_GATE(0.5)·Q_adj_med ⇒ ref 链整链剔除
  链级降级：adj 链 Q_med < Q_FLOOR ⇒ adj 链失效；两链皆失效
    ⇒ chain_dead（上层初值回退全零，K31-2 第 3 条）

接线（K31-2，phase2 棒 3b）：
  PA 输出 est['sp']（存活链 WLS）作全帧搜索初值（替代 T1 序贯初始化的职责位）；
  est['chain_dead'] ⇒ 初值回退全零（= 零初值 m4 全搜，V6 已证 200 档不爆的安全底）。
"""

import numpy as np

# ── 通用常数（预注册；不因结果回调）─────────────────────
W_COARSE = 8.0      # 粗窗半径 px
W_FINE = 1.0        # 细窗半径 px
Q_FLOOR = 5.0       # 峰质量绝对底线（z-score）
KAPPA_MED = 0.5     # 帧级相对阈系数
REF_GATE = 0.5      # ref 链链级比例门控（棒 2.6 定标，一次性）
NB_W = 64           # 白化径向 bin 数
F_LO = 1.0 / 150.0  # 带界（p23_energy 同源）
F_HI = 1.0 / 4.0


def _wavelength(kv):
    av = kv * 1e3
    return 12.2643247 / np.sqrt(av + av**2 * 0.978466e-6)


def _ctf2_2d(dist, df, pixel_a, kv, cs_mm, amp_w, bfactor):
    """2D 逐像素 CTF²@df（含 B-factor 包络）。与 p23_energy.py 的 1D bin 版同一解析式。"""
    lam = _wavelength(kv)
    k2 = dist ** 2
    chi = np.pi * lam * k2 * (df - 0.5 * cs_mm * 1e7 * lam**2 * k2)
    ctf = np.sqrt(1.0 - amp_w**2) * np.sin(chi) - amp_w * np.cos(chi)
    ctf2 = ctf ** 2
    if bfactor > 0:
        ctf2 = ctf2 * np.exp(-bfactor / 4.0 * k2)
    return ctf2


def _freq_grid(cxH, cxX, pixel_a):
    """与 PhaseShifter / M4Scorer 一致的 (fx, fy) 网格 → 2D 距离。"""
    xW = (cxX - 1) * 2
    fx = np.arange(cxX, dtype=np.float64) / (xW * pixel_a)
    fy = np.zeros(cxH, dtype=np.float64)
    half = cxH // 2
    fy[:half] = np.arange(half) / (cxH * pixel_a)
    fy[half:] = (np.arange(half, cxH) - cxH) / (cxH * pixel_a)
    FY, FX = np.meshgrid(fy, fx, indexing='ij')
    return FX, FY, np.sqrt(FX**2 + FY**2)


def _parab(p, n, get):
    """3 点亚像素：对数抛物线（样本非正或退化时回退幅度抛物线；邻居 -inf 退回整数）。"""
    def _amp(a, b, c):
        den = a - 2.0 * b + c
        if den == 0:
            return 0.0
        return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))

    a, b, c = get((p - 1) % n), get(p), get((p + 1) % n)
    if not (np.isfinite(a) and np.isfinite(c)):
        return 0.0
    if a > 0 and b > 0 and c > 0:
        la, lb, lc = np.log(a), np.log(b), np.log(c)
        den = la - 2.0 * lb + lc
        if den < 0:
            return float(np.clip(0.5 * (la - lc) / den, -0.5, 0.5))
    return _amp(a, b, c)


def _chain_gate(adj, refs, chain_degrade):
    """链级判定：
    · adj 链：Q_med < Q_FLOOR ⇒ 整链剔除。
    · ref 链：Q_med < REF_GATE·Q_adj_med（adj 活时）或 < Q_FLOOR（adj 死时）⇒ 整链剔除。
    · 两链皆失效 ⇒ pairs_used 为空（上层据此全片降级）。"""
    Q_adj_med = float(np.median([p[3] for p in adj])) if adj else 0.0
    Q_ref_med = float(np.median([p[3] for p in refs])) if refs else 0.0
    if not chain_degrade:
        adj_alive, ref_alive = True, True
    else:
        adj_alive = Q_adj_med >= Q_FLOOR
        if adj_alive:
            ref_alive = Q_ref_med >= REF_GATE * Q_adj_med
        else:
            ref_alive = Q_ref_med >= Q_FLOOR
    pairs_used = (adj if adj_alive else []) + (refs if ref_alive else [])
    return adj_alive, ref_alive, pairs_used, Q_adj_med, Q_ref_med


def wls_fuse(nF, pairs, eps=1e-9):
    """约束 s_0=0 的 WLS（每轴独立线性；权重 = Q）。"""
    nP = len(pairs)
    A = np.zeros((nP, nF))
    b = np.zeros((nP, 2))
    wgt = np.zeros(nP)
    for r, (i, j, d, q) in enumerate(pairs):
        A[r, j] += 1.0
        A[r, i] -= 1.0
        b[r] = d
        wgt[r] = max(float(q), 0.0)
    A1 = A[:, 1:]
    AtWA = A1.T @ (wgt[:, None] * A1) + eps * np.eye(nF - 1)
    s = np.zeros((nF, 2))
    for ax in (0, 1):
        s[1:, ax] = np.linalg.solve(AtWA, A1.T @ (wgt * b[:, ax]))
    return s


class PhaseAligner:
    """生产版 PhaseAligner：estimate(xf) → 位移初值 + 峰质量 + 链级降级信号。

    域参数化（替代 dev 版模块级重绑）：cxX/cxH/xW = XCF 压缩/实域尺寸，
    pixel_a = XCF 像素 (Å)，df = 散焦 (Å)（与管线 prior 生成同源 auto_df），
    kv/cs_mm/amp_w/bfactor = CTF 模型参数（与评分核同源）。
    """

    def __init__(self, cxX, cxH, xW, pixel_a, df,
                 kv=300.0, cs_mm=2.7, amp_w=0.07, bfactor=150.0, whiten=True):
        self.cxX, self.cxH, self.xW = int(cxX), int(cxH), int(xW)
        self.pixel_a, self.df = float(pixel_a), float(df)
        self.whiten = bool(whiten)
        # signed-lag 网格（符号约定同 dev 版：CC(i,j) 峰 lag = −(disp_j−disp_i) ⇒ dhat=−lag）
        _yy, _xx = np.meshgrid(np.arange(self.cxH), np.arange(self.xW), indexing='ij')
        self._LAGX = np.where(_xx <= self.xW // 2, _xx, _xx - self.xW).astype(np.float64)
        self._LAGY = np.where(_yy <= self.cxH // 2, _yy, _yy - self.cxH).astype(np.float64)
        # 频率网格 + CTF² + 白化径向 bin（= real26_runner.configure26 重建的域）
        _, _, dist = _freq_grid(self.cxH, self.cxX, self.pixel_a)
        self._DIST = dist
        band = (dist >= F_LO) & (dist <= F_HI)
        self._CTF2 = _ctf2_2d(dist, self.df, self.pixel_a, kv, cs_mm, amp_w, bfactor)
        self._wbins = np.linspace(0.0, float(dist.max()), NB_W + 1)
        self._wbc = 0.5 * (self._wbins[:-1] + self._wbins[1:])
        self._wbi = np.clip(np.digitize(dist.ravel(), self._wbins) - 1, 0, NB_W - 1)
        self._wcnt = np.bincount(self._wbi, minlength=NB_W).astype(np.float64)
        self._c2b = np.bincount(self._wbi, weights=self._CTF2.ravel(),
                                minlength=NB_W) / self._wcnt
        self.stats = {}

    # ── 单对件（whiten_w / pair_cc，域参数化）──
    def whiten_w(self, xf_i, xf_j):
        """C 配对自估白化权 w = CTF²@df / N̂(k)；N̂ = 谷区（CTF²<0.15·带内峰值）的
        |xf|² 径向平均，线性插值到全谱。只用该对自身可测量（无标签）。"""
        p = (np.abs(xf_i).astype(np.float64) ** 2 +
             np.abs(xf_j).astype(np.float64) ** 2) / 2.0
        prof = np.bincount(self._wbi, weights=p.ravel(), minlength=NB_W) / self._wcnt
        band_bins = (self._wbc >= F_LO) & (self._wbc <= F_HI)
        vmax = float(self._c2b[band_bins].max())
        valley = self._c2b < (0.15 * vmax)
        if int(valley.sum()) >= 2:
            nhat = np.interp(self._wbc, self._wbc[valley], prof[valley])
        else:
            nhat = np.full(NB_W, float(prof.mean()))
        nhat = np.maximum(nhat, 1e-12 * float(prof.max()))
        return self._CTF2 / nhat[self._wbi].reshape(self.cxH, self.cxX)

    def pair_cc(self, xf_i, xf_j, w=None):
        prod = np.conj(xf_i) * xf_j
        if w is not None:
            prod = (prod * w).astype(np.complex128)
        return np.fft.irfft2(prod, s=(self.cxH, self.xW))

    # ── 窗搜索 ──
    def _sgn(self, v, n):
        return v - n if v > n / 2.0 else v

    def _window_argmax(self, cc, center_lag, radius):
        m = ((self._LAGX - center_lag[0]) ** 2 +
             (self._LAGY - center_lag[1]) ** 2) <= radius ** 2
        if not m.any():
            m = ((self._LAGX - center_lag[0]) ** 2 +
                 (self._LAGY - center_lag[1]) ** 2) <= (radius + 1) ** 2
        cm = np.where(m, cc, -np.inf)
        py, px = np.unravel_index(int(np.argmax(cm)), cc.shape)
        vals = cc[m]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigma = 1.4826 * mad
        if sigma <= 0:
            sigma = float(np.std(vals))
        q = (float(cc[py, px]) - med) / sigma if sigma > 0 else 0.0
        return (int(py), int(px)), float(q)

    def two_stage_peak(self, cc, pred):
        """两级有界窗：粗窗 → 贴边扩窗×2（一次）→ 细窗亚像素。返回 (dhat(2,), Q)。"""
        pred = np.asarray(pred, dtype=np.float64)
        cl = (-pred[0], -pred[1])
        (py, px), q = self._window_argmax(cc, cl, W_COARSE)
        dh_int = np.array([-self._sgn(px, self.xW), -self._sgn(py, self.cxH)])
        if np.hypot(*(dh_int - pred)) > W_COARSE - 1.0:
            (py, px), q = self._window_argmax(cc, cl, 2.0 * W_COARSE)
            dh_int = np.array([-self._sgn(px, self.xW), -self._sgn(py, self.cxH)])
        cl2 = (float(self._LAGX[py, px]), float(self._LAGY[py, px]))
        (py, px), _ = self._window_argmax(cc, cl2, W_FINE)
        xpk = px + _parab(int(px), self.xW, lambda i: cc[py, i])
        ypk = py + _parab(int(py), self.cxH, lambda i: cc[i, px])
        dhat = np.array([-self._sgn(xpk, self.xW), -self._sgn(ypk, self.cxH)])
        return dhat, q

    def pair_estimate(self, xf_i, xf_j, pred):
        w = self.whiten_w(xf_i, xf_j) if self.whiten else None
        cc = self.pair_cc(xf_i, xf_j, w)
        return self.two_stage_peak(cc, pred)

    # ── 主入口（gate + 链级降级）──
    def estimate(self, xf):
        xf = np.asarray(xf)
        nF = xf.shape[0]
        assert nF >= 2, 'nF >= 2 required'

        # adjacent 链（预测 = 上一增量；首对 pred=0）
        adj = []
        pred = np.zeros(2)
        for j in range(nF - 1):
            dh, q = self.pair_estimate(xf[j], xf[j + 1], pred)
            adj.append((j, j + 1, dh, q))
            pred = dh
        incs = np.array([p[2] for p in adj]) if adj else np.zeros((0, 2))
        s_adj = np.vstack([np.zeros((1, 2)), np.cumsum(incs, axis=0)])

        # reference 链（固定首帧；预测 = adj 链拼接绝对位移 ⇒ 窗跟随大幅漂移）
        refs = []
        for j in range(1, nF):
            dh, q = self.pair_estimate(xf[0], xf[j], s_adj[j])
            refs.append((0, j, dh, q))
        s_ref = np.vstack([np.zeros((1, 2)),
                           np.array([p[2] for p in refs]) if refs else np.zeros((0, 2))])

        # 链级门控 + 链级降级（棒 2.6）
        adj_alive, ref_alive, pairs_used, Q_adj_med, Q_ref_med = _chain_gate(
            adj, refs, True)
        chain_dead = not (adj_alive or ref_alive)

        # 帧级降级位（K31-2 不用于初值分支，仅记录/上报）
        if pairs_used:
            Qall = np.array([p[3] for p in pairs_used])
            q_thresh = float(max(Q_FLOOR, KAPPA_MED * float(np.median(Qall))))
            Q_frame = np.zeros(nF)
            for j in range(nF):
                rel = [p[3] for p in pairs_used if p[0] == j or p[1] == j]
                Q_frame[j] = float(np.median(rel)) if rel else 0.0
            degraded = Q_frame < q_thresh
        else:
            q_thresh = float(Q_FLOOR)
            Q_frame = np.zeros(nF)
            degraded = np.ones(nF, bool)
        if chain_dead:
            degraded = np.ones(nF, bool)

        sp = wls_fuse(nF, pairs_used) if pairs_used else np.zeros((nF, 2))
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
