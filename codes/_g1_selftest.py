#!/usr/bin/env python3
""" _g1_selftest.py — Task35 棒 1 本机自测：xp 抽象层 + numpy 模拟 GPU 路径。

目的：本机无 GPU，无法跑 cupy；改为用「xp 抽象层 + numpy 后端」验证
**全部 GPU 镜像件与原版 CPU 实现数学定义一致**——p23_xp 的镜像函数
逐操作复刻原版算子/dtype/操作数顺序，因此在 numpy 后端下应与原版
**逐位一致**（bitwise）。任何不等 = 移植引入了数学改动 = FAIL。

覆盖（GPU 镜像件 × 原版）：
  T1  GpuPhaseShifter.shift / shift_batch   vs PhaseShifterFast.shift
  T2  GpuFastCTFScorer.fast_score(_batch)   vs FastCTFScorer.fast_score
  T3  _scan4_gpu（无罚/带罚）               vs parabola_scan_opt / _tc_parabola_scan
  T4  p23_search_gpu                        vs p23_search（含 init_shifts/active_frames）
  T5  p23_search_seq_gpu（T1+T2 开/关）     vs p23_search_seq
  T6  p23_patch_search_gpu                  vs p23_patch_search
  T7  PatchFieldGPU.correct（int/bilinear） vs PatchField.correct（stride 1/16 × fdtype f32/f64）
  T8  RampCroppedGPU.apply                  vs RampCropped.apply
  T9  build_xcf_stack（batch=1/3）          vs 原 Step0 循环逐行参照
  T10 correct_global_from_xf_gpu            vs correct_global_from_xf

cupy 后端不在本机判据内（无 GPU）：其差异仅允许来自底层实现
（FFT/超越函数 ulp、bincount 归约顺序），由集群判据（cc≥0.999 +
ctf_cc |Δ|≤2e-4 + df 一致）覆盖。

判定口径（明文，不允许放宽）：全部用例一律 **逐位一致**
（np.array_equal，含 dtype 相等）方判 PASS；不存在任何容差/阈值；
「数学等价但浮点序不同」的差异同样判 FAIL——如需接受某项差异，
必须先给出等价性证明并改判定实现，不得只改比较。

用法：python _g1_selftest.py   （纯本地小样本，数秒级）
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import p23_xp as _XPM
import p23_score as P23
import p23_align as PA
from p23_xp import (GpuPhaseShifter, GpuFastCTFScorer, PatchFieldGPU,
                    RampCroppedGPU, build_xcf_stack, correct_global_from_xf_gpu,
                    PhaseAlignerGPU)
from p23_refine import PatchField, RampCropped, fourier_crop

assert _XPM.get_device() == 'cpu', '本自测必须在 numpy 后端（默认）运行'

RESULTS = []


def report(tid, ok, detail=''):
    RESULTS.append((tid, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tid} {detail}", flush=True)


def bit_eq(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)


def max_abs(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max()) if a.size else 0.0


def synth_xf(rng, nF, cxH, cxX):
    """合成 XCF 帧谱（complex64，hermitian 约束不必要——搜索只吃数组）。"""
    re = rng.normal(0, 1, (nF, cxH, cxX)) + 0.5 * rng.normal(0, 1, (cxH, cxX))
    im = rng.normal(0, 1, (nF, cxH, cxX))
    return (re + 1j * im).astype(np.complex64)


def main():
    rng = np.random.default_rng(20261026)
    cxH, cxX = 64, 33           # rfft 压缩谱形（Nx=64, Ny=64）
    nF = 6

    # ══ T1 移位器 ══
    sh_ref = PA.PhaseShifterFast(cxX, cxH)
    sh_gpu = GpuPhaseShifter(cxX, cxH)
    xf = synth_xf(rng, nF, cxH, cxX)
    ok = True; mx = 0.0
    for i in range(nF):
        for sx, sy in [(0.0, 0.0), (1.7, -2.3), (-3.9, 5.1)]:
            a = sh_ref.shift(xf[i], sx, sy)
            b = sh_gpu.shift(xf[i], sx, sy)
            ok &= bit_eq(a, b)
            mx = max(mx, max_abs(a, b))
    report('T1 GpuPhaseShifter.shift 逐位', ok, f'max|Δ|={mx}')

    sxs = np.array([0.0, 1.7, -3.9, 2.2])
    sys_ = np.array([0.0, -2.3, 5.1, -0.4])
    ok = True; mx = 0.0
    for i in range(nF):
        b4 = sh_gpu.shift_batch(xf[i], sxs, sys_)
        for j in range(4):
            a = sh_ref.shift(xf[i], sxs[j], sys_[j])
            ok &= bit_eq(a, b4[j])
            mx = max(mx, max_abs(a, b4[j]))
    report('T1b shift_batch vs 4×shift 逐位', ok, f'max|Δ|={mx}')

    # ══ T2 评分核 ══
    df = 12000.0
    fs_ref = P23.FastCTFScorer(df, cxH, cxX, pixel_a=1.04, kv=300.0, cs_mm=2.7,
                               amp_w=0.07, bfactor=150.0)
    fs_gpu = GpuFastCTFScorer(df, cxH, cxX, pixel_a=1.04, kv=300.0, cs_mm=2.7,
                              amp_w=0.07, bfactor=150.0)
    ok = True; mx = 0.0
    for i in range(nF):
        a = fs_ref.fast_score(xf[i])
        b = fs_gpu.fast_score(xf[i])
        ok &= (float(a) == float(b))
        mx = max(mx, abs(float(a) - float(b)))
    report('T2 GpuFastCTFScorer.fast_score 逐位', ok, f'max|Δ|={mx:.3e}')

    B = 4
    X4 = np.stack([sh_ref.shift(xf[i], sxs[i], sys_[i]) for i in range(B)])
    a4 = np.array([fs_ref.fast_score(X4[i]) for i in range(B)])
    b4 = fs_gpu.fast_score_batch(X4)
    ok = np.array_equal(a4, b4)
    report('T2b fast_score_batch vs 4×fast_score 逐位', ok,
           f'max|Δ|={max_abs(a4, b4):.3e}')

    # ══ T2c 评分核归约（R1：stable-sort+reduceat）空 bin / 变几何场景 ══
    # [Task36·棒2] 覆盖「径向 bins 有空段」与不同谱形的逐位（reduceat 段起点
    # 只含非空 bin；空 bin 填 0 与原 divide-where 语义一致）。
    ok_all = True
    n_empty_tot = 0
    for (h_c, x_c, pa_) in ((64, 33, 1.04), (96, 49, 2.6), (48, 25, 3.5)):
        f_a = P23.FastCTFScorer(df, h_c, x_c, pixel_a=pa_, kv=300.0, cs_mm=2.7,
                                amp_w=0.07, bfactor=150.0)
        f_b = GpuFastCTFScorer(df, h_c, x_c, pixel_a=pa_, kv=300.0, cs_mm=2.7,
                               amp_w=0.07, bfactor=150.0)
        n_empty_tot += int((f_a._counts == 0).sum())
        xg = synth_xf(rng, 3, h_c, x_c)
        a1 = np.array([f_a.fast_score(xg[i]) for i in range(3)])
        b1 = f_b.fast_score_batch(xg)
        ok = np.array_equal(a1, b1)
        ok_all &= ok
        if not ok:
            report(f'T2c scorer h={h_c} x={x_c} pa={pa_}', False,
                   f'max|Δ|={max_abs(a1, b1):.3e}')
    report(f'T2c 评分核 reduceat 空bin/变几何 逐位（3 组几何，累计空 bin {n_empty_tot}）',
           ok_all)

    # ══ T3 扫描（无罚/带罚 × oc 传/不传）══
    al = synth_xf(rng, 1, cxH, cxX)[0]
    sp = rng.normal(0, 2.0, (nF, 2))
    da = [-1.0, -1.0 / 3, +1.0 / 3, +1.0]
    ok = True; det = []
    for k in (0, 3):
        for axis in (0, 1):
            for oc0 in (None, sh_ref.shift(xf[k], 0.0, 0.0)):
                r_ref = P23.parabola_scan_opt(da, al, xf, sp, k, axis, fs_ref,
                                              sh_ref, 1.04, oc=oc0)
                r_gpu = PA.parabola_scan_opt_gpu(da, al, xf, sp, k, axis, fs_gpu,
                                                 sh_gpu, 1.04, oc=oc0)
                eq = (r_ref[0] == r_gpu[0] and r_ref[1] == r_gpu[1]
                      and bit_eq(r_ref[2], r_gpu[2]))
                ok &= eq
                det.append((k, axis, oc0 is not None, eq))
    report('T3 parabola_scan_opt_gpu 逐位（顶点/得分/oc）', ok,
           f'{sum(1 for d in det if d[3])}/{len(det)}')

    lamS = 3.7 * 1.0 * nF
    ok = True; det = []
    for k in (1, 4):
        for axis in (0, 1):
            r_ref = PA._tc_parabola_scan(da, al, xf, sp, k, axis, fs_ref,
                                         sh_ref, 1.04, lamS)
            r_gpu = PA._tc_parabola_scan_gpu(da, al, xf, sp, k, axis, fs_gpu,
                                             sh_gpu, 1.04, lamS)
            eq = (r_ref[0] == r_gpu[0] and r_ref[1] == r_gpu[1]
                  and bit_eq(r_ref[2], r_gpu[2]))
            ok &= eq
            det.append(eq)
    report('T3b _tc_parabola_scan_gpu（T2 罚）逐位', ok, f'{sum(det)}/{len(det)}')

    # ══ T4 p23_search 全流程 ══
    xf_s = synth_xf(rng, nF, cxH, cxX)
    kw = dict(rounds=3, pixel_a=1.04, init_step=1.0, min_step=0.3, kernel='template',
              df_init='auto')
    sp_a, al_a, _ = PA.p23_search(xf_s, cxX, cxH, tag='t4a', **kw)
    sp_b, al_b, _ = PA.p23_search_gpu(xf_s, cxX, cxH, tag='t4b', xf_host=xf_s, **kw)
    ok = bit_eq(sp_a, sp_b) and bit_eq(al_a, al_b)
    report('T4 p23_search_gpu vs p23_search（sp+al 逐位）', ok,
           f'sp max|Δ|={max_abs(sp_a, sp_b):.3e} al max|Δ|={max_abs(al_a, al_b):.3e}')

    init = rng.normal(0, 1.0, (nF, 2))
    act = rng.random(nF) > 0.3
    sp_a, al_a, _ = PA.p23_search(xf_s, cxX, cxH, tag='t4c', init_shifts=init,
                                  active_frames=act, **kw)
    sp_b, al_b, _ = PA.p23_search_gpu(xf_s, cxX, cxH, tag='t4d', init_shifts=init,
                                      active_frames=act, xf_host=xf_s, **kw)
    ok = bit_eq(sp_a, sp_b) and bit_eq(al_a, al_b)
    report('T4b init_shifts+active_frames（离群重对齐形态）逐位', ok)

    # ══ T5 p23_search_seq（T1/T2 开关组合）══
    ok_all = True
    for seq_init, lam in [(True, 0.0), (True, 1.0), (False, 1.0)]:
        sp_a, al_a, _ = PA.p23_search_seq(xf_s, cxX, cxH, rounds=2, pixel_a=1.04,
                                          kernel='template', df_init='auto',
                                          seq_init=seq_init, lam=lam,
                                          tag='t5a', log=lambda *a, **k: None)
        sp_b, al_b, _ = PA.p23_search_seq_gpu(xf_s, cxX, cxH, rounds=2, pixel_a=1.04,
                                              kernel='template', df_init='auto',
                                              seq_init=seq_init, lam=lam,
                                              tag='t5b', log=lambda *a, **k: None,
                                              xf_host=xf_s)
        ok = bit_eq(sp_a, sp_b) and bit_eq(al_a, al_b)
        ok_all &= ok
        report(f'T5 p23_search_seq_gpu (seq={seq_init}, lam={lam}) 逐位', ok)
    ok = ok_all

    # ══ T6 patch 搜索回退验证（[Task37 第三轮] gpu patch 回退 CPU 路径）══
    # 设计决定：--device gpu 时 patch 搜索整体回退 CPU 实现（与 CPU 逐位同源）；
    # 证据：集群 12 部对跑（nF%4!=0 的 10655/10204 sp_patch 差 1.05–2.93 px）
    # + pgn=1 诊断（3.64 px，排除分组因素）⇒ patch 离散 argmax 对 FFT 实现差
    # 敏感、GPU 化不可根除（详见 p23_align Step4 注释）。回退后 patch 搜索
    # 与 CPU 共用同一实现，本用例改为验证其确定性与尾组形状语义：
    #   · group_frames 尾组 = 剩余帧的 mean（nG = ceil(nF/gn)，尾组帧数断言）；
    #   · 同输入两次独立调用 p23_patch_search 逐位一致（确定性）。
    # gpu 回退接线的端到端逐位由 P23_XP_SIM 三臂对照覆盖（见棒 2 报告）。
    psY, psX = 48, 64
    p_cmpX = psX // 2 + 1
    ok_all = True
    for nF6, gn6 in ((6, 2), (10, 4), (7, 4), (13, 4), (50, 4)):
        patch = np.abs(rng.normal(0, 1, (nF6, psY, psX))).astype(np.float32)
        grouped = PA.group_frames(patch, gn6) if gn6 > 1 else patch
        nG6 = grouped.shape[0]
        tail = nF6 % gn6 if gn6 > 1 else 0
        exp_nG = nF6 // gn6 + (1 if tail else 0) if gn6 > 1 else nF6
        exp_tail_frames = tail if tail else gn6
        shape_ok = (nG6 == exp_nG)
        ok_all &= shape_ok
        sp_a, _ = PA.p23_patch_search(grouped, psY, p_cmpX, rounds=2, pixel_a=1.04,
                                      kernel='template', df_init='auto', tag=f't6a{nF6}')
        sp_b, _ = PA.p23_patch_search(grouped, psY, p_cmpX, rounds=2, pixel_a=1.04,
                                      kernel='template', df_init='auto', tag=f't6b{nF6}')
        det_ok = bit_eq(sp_a, sp_b)
        ok_all &= det_ok
        if not (shape_ok and det_ok):
            report(f'T6 nF={nF6} gn={gn6} (nG={nG6})', False,
                   f'shape_ok={shape_ok} det_ok={det_ok}')
    report(f'T6 patch 回退路径（CPU 实现）确定性 + group_frames 尾组语义'
           f'（5 组帧数×分组，含尾组 2/3/1 帧的不满员场景）', ok_all)

    # ══ T7 PatchField gather ══
    W, H = 192, 160
    ok_all = True
    for stride in (16, 1):
        for fdtype in (np.float32, np.float64):
            centers = np.column_stack([rng.integers(8, W - 8, 5),
                                       rng.integers(8, H - 8, 5)]).astype(np.float32)
            bad = np.zeros(5, bool)
            pf = PatchField(W, H, centers, bad, stride=stride, fdtype=fdtype)
            pfG = PatchFieldGPU(pf)
            frame = rng.integers(0, 4096, (H, W)).astype(np.uint16)
            shifts = rng.normal(0, 3.0, (5, 2)).astype(np.float32)
            for interp in ('bilinear', 'int'):
                a = pf.correct(frame, shifts, interp=interp)
                b = pfG.correct(frame, shifts, interp=interp)
                ok = bit_eq(a, b)
                ok_all &= ok
                report(f'T7 PatchFieldGPU {interp} stride={stride} '
                       f'dtype={fdtype.__name__} 逐位', ok,
                       f'max|Δ|={max_abs(a, b):.3e}')
    ok = ok_all

    # ══ T8 RampCropped ══
    in_cmpY, in_cmpX = 160, 97      # H=160, W=192
    out_cmpY, out_cmpX = 40, 25     # bin4
    ramp = RampCropped(in_cmpY, in_cmpX, out_cmpX, out_cmpY)
    rampG = RampCroppedGPU(ramp)
    ok_all = True
    for sx, sy in [(0.0, 0.0), (2.7, -1.9), (-5.3, 4.2)]:
        cropped = (rng.normal(0, 1, (out_cmpY, out_cmpX))
                   + 1j * rng.normal(0, 1, (out_cmpY, out_cmpX))).astype(np.complex64)
        a = ramp.apply(cropped.copy(), sx, sy)
        b = rampG.apply(cropped.copy(), sx, sy)
        ok = bit_eq(a, b)
        ok_all &= ok
        mx = max_abs(a, b)
    report('T8 RampCroppedGPU.apply 逐位', ok_all, f'max|Δ|={mx:.3e}')

    # ══ T9 XCF 栈构建 vs 原 Step0 循环参照 ══
    nF9, H9, W9 = 5, 64, 96
    src = rng.integers(0, 4096, (nF9, H9, W9)).astype(np.uint16)
    src_mm = np.load  # noqa（占位；直接用内存数组，mmap 语义由 asarray 保持）
    norm_bin2 = float((H9 // 2) * (W9 // 2))

    def ref_step0(src, nF, H, W, cxH, cxX, norm_bin2):
        """原 p23_align.main Step0 循环的逐行副本（仅作自测参照，不改生产代码）。"""
        xf = np.zeros((nF, cxH, cxX), np.complex64)
        for i in range(nF):
            _fr = np.asarray(src[i], dtype=np.float32)
            fbi = (_fr[::2, ::2] + _fr[1::2, ::2] + _fr[::2, 1::2]
                   + _fr[1::2, 1::2]) * np.float32(0.25)
            ff = P23.fft_rfft2(fbi, workers=2) / norm_bin2
            r = np.zeros((cxH, cxX), np.complex64)
            cH = min(cxH // 2, ff.shape[0] // 2); cX = min(cxX, ff.shape[1])
            r[:cH, :cX] = ff[:cH, :cX]
            if cxH - cH > 0 and ff.shape[0] - cH > 0:
                r[cxH - cH:, :cX] = ff[ff.shape[0] - cH:, :cX]
            xf[i] = r
        return xf

    # 参照 XCF 尺寸（2.0Å 定标逻辑同 production：这里直接取 bin2 后整谱）
    cxH9, cxX9 = H9 // 2, W9 // 4 + 1
    ok_all = True
    for batch in (1, 3):
        b = build_xcf_stack(src, nF9, H9, W9, cxH9, cxX9, norm_bin2,
                            fft_workers=2, batch=batch)
        r = ref_step0(src, nF9, H9, W9, cxH9, cxX9, norm_bin2)
        ok = bit_eq(b, r)
        ok_all &= ok
        report(f'T9 build_xcf_stack batch={batch} vs Step0 参照 逐位', ok)
    ok = ok_all

    # ══ T10 全局校正（判定口径：仅逐位；覆盖 batch×sp-dtype 全组合）══
    # 本用例两次抓出真实缺陷（numpy 版本敏感的隐式 dtype 提升）：
    #   ① 批量版把 float32 位移强转 float64；
    #   ② 改「保留 float32」后在 numpy 1.26 下又炸——根因是标量-标量与
    #      数组-标量的隐式提升规则随版本不同：
    #      numpy 1.26（value-based）：np.float32 标量 × pyfloat → float64，
    #                                 float32 数组 × pyfloat → float32（两路不一致）；
    #      numpy 2.x（NEP50 弱标量）：两者同为 float32（碰巧一致）。
    #      ⇒ float32 sp 子例只在 1.26 FAIL（本机 2.x 漏检）。
    # 最终修复 = 参考与镜像双侧把相位频率计算显式钉 float64（= 集群 1.26
    # 生产语义；1.26 上逐位 no-op），见 p23_align/p23_xp/p23_refine 的
    # [Task35·dtype 纪律] 注释。
    sh_ref10 = PA.PhaseShifterFast(cxX9, cxH9)
    sh_gpu10 = GpuPhaseShifter(cxX9, cxH9)
    xc = synth_xf(rng, nF9, cxH9, cxX9)
    ok_all = True
    n_case = 0
    for sp_dt in (np.float32, np.float64):
        for draw in range(2):
            sp_xcf = rng.normal(0, 3.0, (nF9, 2)).astype(sp_dt)
            a = PA.correct_global_from_xf(xc, sp_xcf, cxH9, W9 // 2, sh_ref10,
                                          fft_workers=2, norm_bin2=norm_bin2)
            for batch in (1, 2, 3):
                b = correct_global_from_xf_gpu(xc, sp_xcf, cxH9, W9 // 2, sh_gpu10,
                                               norm_bin2=norm_bin2,
                                               fft_workers=2, batch=batch)
                ok = bit_eq(a, b)
                ok_all &= ok
                n_case += 1
                if not ok:
                    report(f'T10 case sp={sp_dt.__name__} draw={draw} batch={batch}',
                           False, f'max|Δ|={max_abs(a, b):.3e}（逐位不等，FAIL）')
    report(f'T10 correct_global_from_xf_gpu 逐位（{n_case} 例：sp f32/f64 × 2 draws '
           f'× batch 1/2/3，判定=逐位，无阈值）', ok_all)

    # ══ T11 PA 相位层镜像（[Task36·棒2·R2] PhaseAlignerGPU vs PhaseAligner）══
    # 判定口径：逐位（dict 各字段 np.array_equal / 标量 ==；pairs 逐对 dh/q 全等）。
    import p23_phase as PP
    cxA, cxHA, xWA = 33, 64, 64
    nF11 = 6
    xf11 = synth_xf(rng, nF11, cxHA, cxA)
    pa_ref = PP.PhaseAligner(cxA, cxHA, xWA, 1.04, 12000.0, kv=300.0, cs_mm=2.7,
                             amp_w=0.07, bfactor=150.0)
    pa_gpu = PhaseAlignerGPU(cxA, cxHA, xWA, 1.04, 12000.0, kv=300.0, cs_mm=2.7,
                             amp_w=0.07, bfactor=150.0)
    # 单对件：whiten_w / pair_cc / two_stage_peak / pair_estimate 逐位
    ok_all = True
    w_r = pa_ref.whiten_w(xf11[0], xf11[1])
    w_g = pa_gpu.whiten_w(xf11[0], xf11[1])
    ok_all &= bit_eq(w_r, w_g)
    cc_r = pa_ref.pair_cc(xf11[0], xf11[1], w_r)
    cc_g = pa_gpu.pair_cc(xf11[0], xf11[1], w_g)
    ok_all &= bit_eq(cc_r, cc_g)
    for pred in (np.zeros(2), np.array([1.3, -2.1]), np.array([-9.0, 7.5])):
        d_r, q_r = pa_ref.two_stage_peak(cc_r, pred)
        d_g, q_g = pa_gpu.two_stage_peak(cc_g, pred)
        ok_all &= (np.array_equal(d_r, d_g) and q_r == q_g)
    pred0 = np.zeros(2)
    d_r, q_r = pa_ref.pair_estimate(xf11[2], xf11[3], pred0)
    d_g, q_g = pa_gpu.pair_estimate(xf11[2], xf11[3], pred0)
    ok_all &= (np.array_equal(d_r, d_g) and q_r == q_g)
    report('T11a PA 单对件（whiten/pair_cc/peak/pair_estimate）逐位', ok_all)

    # 全链 estimate：dict 字段逐位 + pairs 逐对
    est_r = pa_ref.estimate(xf11)
    est_g = pa_gpu.estimate(xf11)
    ok_f = True
    ok_f &= bit_eq(est_r['sp'], est_g['sp'])
    ok_f &= bit_eq(est_r['s_adj'], est_g['s_adj'])
    ok_f &= bit_eq(est_r['s_ref'], est_g['s_ref'])
    ok_f &= bit_eq(est_r['Q_frame'], est_g['Q_frame'])
    ok_f &= bit_eq(est_r['degraded'], est_g['degraded'])
    ok_f &= (est_r['q_thresh'] == est_g['q_thresh'])
    ok_f &= (len(est_r['pairs_all']) == len(est_g['pairs_all']))
    for (i1, j1, dh1, q1), (i2, j2, dh2, q2) in zip(est_r['pairs_all'], est_g['pairs_all']):
        ok_f &= (i1 == i2 and j1 == j2 and np.array_equal(dh1, dh2) and q1 == q2)
    ok_f &= (pa_ref.stats['n_pairs'] == pa_gpu.stats['n_pairs']
             and pa_ref.stats['q_adj_med'] == pa_gpu.stats['q_adj_med']
             and pa_ref.stats['q_ref_med'] == pa_gpu.stats['q_ref_med'])
    report('T11b PhaseAlignerGPU.estimate 全链 逐位（sp/链/门控/逐对）', ok_f)

    # ══ 汇总 ══
    n_ok = sum(1 for _, o in RESULTS if o)
    print(f"\n===== _g1_selftest 汇总：{n_ok}/{len(RESULTS)} PASS "
          f"(numpy 后端 = GPU 镜像件数学一致性) =====", flush=True)
    if n_ok != len(RESULTS):
        sys.exit(1)


if __name__ == '__main__':
    main()
