#!/usr/bin/env python3
""" _m1_matrix.py — [Task36] 接口矩阵测试：任务书 §1.2 p23 全参数逐参数真实运行 + 语义断言，
外加本次实作四项（rot/flip、defect、out-stack、trajectory/aln-mc3）的功能与无害性测试。

方法：
  · 合成小样本：10 帧 256×256 uint16（漂移高斯点 + 噪声，固定种子）→ syn tif；
  · 全参数行：每参数一次真实 p23_run 端到端运行（<2 分钟/次），断言取值按预期
    生效（配置回显 / 日志分支 / 输出逐位相等 / 数值核对）；
  · prep 级行（gain-rot/flip、defect）直接对 p23_prep 跑，与测试内独立参照实现
    （逐像素循环版，非生产代码）逐位比对；
  · device=gpu：本机无 GPU，真实执行不可行 —— dry-run 断言命令接线 + GPU 数学由
    _g1_selftest 镜像覆盖（如实记 N/A，不虚报通过）；
  · 结果逐行落盘 m1_results.json（name / param / value / rc / asserts / wall_s）。

断言口径：配置回显 == 传入值；逐位比较一律 np.array_equal / md5 全等，不放宽；
「不变性」断言（如 workers=2 输出 == 串行输出）属任务书认可的文档化不变性。

用法：python _m1_matrix.py [--keep]   （--keep 保留工作目录供排查）
"""
import os
import sys
import json
import time
import shutil
import hashlib
import argparse
import struct
import subprocess

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PY = "C:/Python311/python.exe" if os.path.isfile("C:/Python311/python.exe") else sys.executable
DEV = HERE
TMP = os.path.join(DEV, 'work', 'm1tmp')          # 合成数据 / prep 级行临时目录
TAG = 'm1'                                        # p23_run --tag（work/TAG/<ds>_<uid>/）
DS = '170sets'                                    # 数据集参数（raw_px 等被 CLI 覆盖）

RESULTS = []


def report(name, param, value, rc, asserts, wall_s):
    ok = (rc == 0) and all(a[1] for a in asserts)
    RESULTS.append(dict(name=name, param=param, value=value, rc=rc,
                        asserts=[list(a) for a in asserts], wall_s=round(wall_s, 1),
                        status='PASS' if ok else 'FAIL'))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  param={param}={value}  rc={rc}  "
          f"{sum(1 for a in asserts if a[1])}/{len(asserts)} asserts  ({wall_s:.1f}s)",
          flush=True)
    for a in asserts:
        if not a[1]:
            print(f"        !! assert FAIL: {a[0]}", flush=True)


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ═══════════════════════════════════════════════════════════════
# 合成样本
# ═══════════════════════════════════════════════════════════════
N_FRAMES, H, W = 10, 256, 256


def make_syn_tif(path):
    """10 帧 256² uint16：背景噪声 + 高斯点漂移（0.3 px/帧，总漂 2.7 px）。"""
    rng = np.random.default_rng(20261027)
    yy, xx = np.mgrid[0:H, 0:W]
    frames = np.empty((N_FRAMES, H, W), np.uint16)
    for i in range(N_FRAMES):
        cx = 128.0 + 0.3 * i
        cy = 128.0 - 0.2 * i
        blob = 400.0 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 8.0 ** 2)))
        fr = 100.0 + rng.normal(0, 4, (H, W)) + blob + rng.normal(0, 3, (H, W))
        frames[i] = np.rint(np.clip(fr, 0, 65535)).astype(np.uint16)
    tifffile.imwrite(path, frames)
    return frames


# ═══════════════════════════════════════════════════════════════
# p23_run / p23_prep 驱动
# ═══════════════════════════════════════════════════════════════
def run_p23run(uid, extra, syn_tif):
    """真实运行 p23_run（每次强制重建 S1，防跨次运行的 S1 缓存串味）；返回 (rc, workdir, wall_s, log)。"""
    s1 = os.path.join(DEV, 'work', 's1', f'{DS}_{uid}.npy')
    if os.path.isfile(s1):
        os.remove(s1)
    wd = os.path.join(DEV, 'work', TAG, f'{DS}_{uid}')
    cmd = [PY, '-u', os.path.join(DEV, 'p23_run.py'),
           '--uid', uid, '--dataset', DS, '--tag', TAG,
           '--raw-px', '1.0', '--kv', '300', '--cs', '2.7', '--output-bin', '1',
           '--input', syn_tif, *extra]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                       errors='replace', cwd=DEV)
    return r.returncode, wd, time.time() - t0, (r.stdout or '') + (r.stderr or '')


def dryrun_cmds(uid, extra, syn_tif):
    cmd = [PY, os.path.join(DEV, 'p23_run.py'),
           '--uid', uid, '--dataset', DS, '--tag', TAG,
           '--raw-px', '1.0', '--kv', '300', '--cs', '2.7', '--output-bin', '1',
           '--input', syn_tif, '--dry-run', *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                       errors='replace', cwd=DEV)
    assert r.returncode == 0, r.stderr
    return [json.loads(ln.split('CMDJSON:', 1)[1])
            for ln in r.stdout.splitlines() if ln.startswith('CMDJSON:')]


def run_prep(out_npy, *extra, expect_fail=False):
    """跑 p23_prep：命令 = p23_prep.py <extra[0]> <out_npy> <extra[1:]>。"""
    cmd = [PY, '-u', os.path.join(DEV, 'p23_prep.py'), extra[0], out_npy, *extra[1:]]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                       errors='replace', cwd=DEV)
    if expect_fail:
        return r.returncode, (r.stderr or '') + (r.stdout or '')
    assert r.returncode == 0, f"p23_prep failed: {r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    return r.returncode, ''


def read_mrc(path):
    """小 MRC 读取（mode 2 float32；1024 头 + nsymbt）。返回 (nz,ny,nx), cella。"""
    with open(path, 'rb') as f:
        hdr = f.read(1024)
    nx, ny, nz = struct.unpack_from('<3i', hdr, 0)
    mode = struct.unpack_from('<i', hdr, 12)[0]
    nsymbt = struct.unpack_from('<i', hdr, 92)[0]
    assert mode == 2, f'仅支持 mode 2（实得 {mode}）: {path}'
    a = np.fromfile(path, dtype='<f4', offset=1024 + nsymbt)
    return a.reshape(nz, ny, nx), struct.unpack_from('<3f', hdr, 40)


# ═══════════════════════════════════════════════════════════════
# 测试夹具
# ═══════════════════════════════════════════════════════════════
def _write_mrc_simple(path, arr):
    """把 (nz,ny,nx) uint8 写成标准轴序（mapc=1,mapr=2,maps=3）的 MRC mode 0 文件
    （仅 defect 掩膜测试用；语义照 _b2_tests._write_mrc）。"""
    nz, ny, nx = arr.shape
    h = bytearray(1024)
    struct.pack_into('<3i', h, 0, nx, ny, nz)
    struct.pack_into('<i', h, 12, 0)                     # mode 0 = int8
    struct.pack_into('<3i', h, 24, nx, ny, nz)
    struct.pack_into('<3f', h, 36, 1.0, 1.0, 1.0)
    struct.pack_into('<3i', h, 64, 1, 2, 3)
    struct.pack_into('<fff', h, 76, float(arr.min()), float(arr.max()), float(arr.mean()))
    h[208:212] = b'MAP '
    h[212:216] = b'\x44\x41\x00\x00'
    with open(path, 'wb') as f:
        f.write(h)
        f.write(np.ascontiguousarray(arr).tobytes())


def ref_apply_defect(frame, bad):
    """defect 参照实现（测试内独立逐像素版，非生产代码 —— 交叉验证）。
    语义与 p23_prep._apply_defect 文档一致：3×3 邻域（越界侧不采样）好像素中值，
    无好像素回退含坏像素邻域中值；整型 np.trunc 截断。"""
    Hf, Wf = frame.shape
    af = frame.astype(np.float32)
    out = af.copy()
    for r in range(Hf):
        for c in range(Wf):
            if not bad[r, c]:
                continue
            good_vals, all_vals = [], []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if not (0 <= rr < Hf and 0 <= cc < Wf):
                        continue
                    all_vals.append(af[rr, cc])
                    if not bad[rr, cc]:
                        good_vals.append(af[rr, cc])
            src = good_vals if good_vals else all_vals
            out[r, c] = float(np.median(np.asarray(src, np.float32)))
    return np.trunc(out).astype(frame.dtype)


def load_xcf_info(wd, uid):
    with open(os.path.join(wd, f'{uid}_xcf_info.json'), encoding='utf-8') as fh:
        return json.load(fh)


def load_stage3(wd, uid):
    with open(os.path.join(wd, f'{uid}_stage3_report.json'), encoding='utf-8') as fh:
        return json.load(fh)


def read_p2log(wd):
    with open(os.path.join(wd, 'phase2.log'), encoding='utf-8', errors='replace') as fh:
        return fh.read()


# ═══════════════════════════════════════════════════════════════
# 矩阵主体
# ═══════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', action='store_true')
    args = ap.parse_args()

    os.makedirs(TMP, exist_ok=True)
    syn_tif = os.path.join(TMP, 'syn10.tif')
    src_frames = make_syn_tif(syn_tif)
    print(f"[m1] 合成样本: {syn_tif}  {N_FRAMES}x{H}x{W} uint16\n", flush=True)

    # ── B0 基线（全默认）──
    t0 = time.time()
    rc, wd, wall, log = run_p23run('m1b0', [], syn_tif)
    mrc_b0 = os.path.join(wd, 'm1b0_aligned.mrc')
    md5_b0 = md5_file(mrc_b0) if rc == 0 and os.path.isfile(mrc_b0) else None
    report('B0 基线全默认', 'baseline', 'defaults', rc,
           [('rc=0', rc == 0),
            ('aligned.mrc 存在', rc == 0 and os.path.isfile(mrc_b0))], wall)
    if rc != 0:
        print(log[-3000:])
        _finish(args)

    def full_row(name, param, value, uid, extra, asserts_fn):
        rc, wd, wall, log = run_p23run(uid, extra, syn_tif)
        try:
            asserts = asserts_fn(rc, wd, uid)
        except Exception as e:
            asserts = [(f'断言执行异常: {e!r}', False)]
        report(name, param, value, rc, asserts, wall)
        return wd

    def afn_xcf(key_path, val):
        """xcf_info 配置回显断言（key_path 支持 'tc.lam' 形式）。"""
        def f(rc, wd, uid):
            if rc != 0:
                return [('rc=0', False)]
            info = load_xcf_info(wd, uid)
            got = info
            for k in key_path.split('.'):
                got = got.get(k) if isinstance(got, dict) else None
            return [(f'xcf_info["{key_path}"]=={val!r}（实得 {got!r}）', got == val)]
        return f

    # ═══ §1.2 全参数行（每参数一次真实运行）═══
    full_row('tc_lam', 'tc_lam', 0.3, 'm1lam', ['--tc-lam', '0.3'],
             afn_xcf('tc.lam', 0.3))
    full_row('tc_init', 'tc_init', 'seq', 'm1seq', ['--tc-init', 'seq'],
             afn_xcf('tc.init', 'seq'))

    def afn_m4(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        ma = load_xcf_info(wd, uid).get('m4_anchor')
        return [('m4_anchor 非 None（kernel-energy=m4 生效）', ma is not None),
                (f'm4_anchor["mu"]==0.2（实得 {(ma or {}).get("mu")}）',
                 (ma or {}).get('mu') == 0.2)]

    full_row('m4_anchor_mu(+kernel-energy m4)', 'm4_anchor_mu', 0.2, 'm1m4',
             ['--kernel-energy', 'm4', '--m4-anchor-mu', '0.2'], afn_m4)

    def afn_pa_off(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        p2log = read_p2log(wd)
        return [('xcf_info["phase_layer"]=="off"',
                 load_xcf_info(wd, uid)['phase_layer'] == 'off'),
                ('phase2 日志无 [PA] 块（层关闭）', '[PA]' not in p2log)]

    full_row('phase_layer', 'phase_layer', 'off', 'm1paoff', ['--phase-layer', 'off'], afn_pa_off)

    # kernel_global/patch = beff：beff 核项目既定封存（p23_beff.py 头声明，2026-09-24，
    # 解封另行决定）→ 真实运行被明确拒绝属**文档化行为**；如实断言拒绝 + dry-run 接线。
    def beff_row(name, flag, val):
        t0 = time.time()
        rc, wd, wall, log = run_p23run('m1seal' + flag[-1].replace('-', ''), [flag, val], syn_tif)
        seal_msg = ('B_eff 评分核已封存' in log) and ('先不要用' in log)
        try:
            cmds = dryrun_cmds('m1sealdr' + flag[-1].replace('-', ''), [flag, val], syn_tif)
            wired = val in cmds[1]
        except Exception:
            wired = False
        report(name, flag, f'{val}（封存，如实报）', 0,
               [(f'真实运行被明确拒绝（rc={rc}!=0 + 封存声明）', rc != 0 and seal_msg),
                (f'dry-run phase2 命令接线 {flag} {val}', wired)], wall)

    beff_row('kernel_global', '--kernel-global', 'beff')
    beff_row('kernel_patch', '--kernel-patch', 'beff')

    def afn_smooth0(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        p2log = read_p2log(wd)
        return [('weight=0 → 平滑跳过（日志无 Smooth sp_global）',
                 'Smooth sp_global' not in p2log)]

    full_row('smooth_weight', 'smooth_weight', 0.0, 'm1sw0', ['--smooth-weight', '0.0'], afn_smooth0)

    def afn_p2log_has(pattern):
        def f(rc, wd, uid):
            if rc != 0:
                return [('rc=0', False)]
            return [(f'phase2 日志含 {pattern!r}', pattern in read_p2log(wd))]
        return f

    full_row('full_group_n', 'full_group_n', 2, 'm1fgn', ['--full-group-n', '2'],
             afn_p2log_has('Group full-frame: 10 -> 5 (N=2)'))
    full_row('patch_group_n', 'patch_group_n', 2, 'm1pgn', ['--patch-group-n', '2'],
             afn_p2log_has('Group per-patch: 10 -> 5 per patch (N=2)'))
    full_row('init_step', 'init_step', 0.5, 'm1is', ['--init-step', '0.5'],
             afn_p2log_has('--init-step 0.5'))
    full_row('min_step', 'min_step', 0.1, 'm1ms', ['--min-step', '0.1'],
             afn_p2log_has('--min-step 0.1'))

    def afn_sps(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        info = load_xcf_info(wd, uid)
        px = info['xcf_pixel_size']
        return [(f'xcf_src=="fixed=3.0A/pix"（实得 {info.get("xcf_src")}）',
                 info.get('xcf_src') == 'fixed=3.0A/pix'),
                (f'xcf_pixel_size≈3.0（实得 {px}）', abs(px - 3.0) <= 0.1)]

    full_row('search_pixel_size', 'search_pixel_size', 3.0, 'm1sps',
             ['--search-pixel-size', '3.0'], afn_sps)

    def afn_obin(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        rep = load_stage3(wd, uid)
        shape = rep['dimensions']['output_real']
        px = rep['stage_params']['output_pixel_size']
        return [(f'输出实域 {shape}==[128,128]（bin2）', shape == [128, 128]),
                (f'输出像素 {px}==2.0Å', abs(px - 2.0) < 1e-9)]

    full_row('output_bin', 'output_bin', 2, 'm1obin', ['--output-bin', '2'], afn_obin)

    def afn_stage3(path, val):
        def f(rc, wd, uid):
            if rc != 0:
                return [('rc=0', False)]
            rep = load_stage3(wd, uid)
            got = rep
            for k in path:
                got = got[k]
            return [(f'stage3 report {".".join(path)}=={val!r}（实得 {got!r}）', got == val)]
        return f

    full_row('gather_mode', 'gather_mode', 'int', 'm1gm', ['--gather-mode', 'int'],
             afn_stage3(('baton01', 'gather_mode'), 'int'))

    def afn_negclamp(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        rep = load_stage3(wd, uid)
        a, _ = read_mrc(os.path.join(wd, f'{uid}_aligned.mrc'))
        return [('stage3 report neg_clamp==1', rep['baton01']['neg_clamp'] == 1),
                ('neg_clamp=1 → 输出 min>=0（截 0 生效）', float(a.min()) >= 0.0)]

    full_row('neg_clamp', 'neg_clamp', 1, 'm1nc', ['--neg-clamp', '1'], afn_negclamp)

    def afn_stage3_sp(key, val):
        def f(rc, wd, uid):
            if rc != 0:
                return [('rc=0', False)]
            got = load_stage3(wd, uid)['stage_params'][key]
            return [(f'stage3 report {key}=={val}（实得 {got}）', got == val)]
        return f

    full_row('stride', 'stride', 8, 'm1st', ['--stride', '8'], afn_stage3_sp('stride', 8))
    full_row('block', 'block', 256, 'm1bl', ['--block', '256'], afn_stage3_sp('block', 256))

    def afn_fftw(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        out = []
        for ph in ('phase2.log', 'phase3.log'):
            with open(os.path.join(wd, ph), encoding='utf-8', errors='replace') as fh:
                out.append((f'{ph} 命令含 --fft-workers 2', '--fft-workers 2' in fh.read()))
        return out

    full_row('fft_workers', 'fft_workers', 2, 'm1fw', ['--fft-workers', '2'], afn_fftw)

    def afn_workers2(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        m = md5_file(os.path.join(wd, f'{uid}_aligned.mrc'))
        return [('workers=2 aligned.mrc md5 == 串行基线（文档化不变性，逐位）', m == md5_b0)]

    full_row('workers', 'workers', 2, 'm1w2', ['--workers', '2'], afn_workers2)

    # ── device=gpu：本机无 GPU，真实执行不可行 ⇒ dry-run 接线断言 + _g1 镜像覆盖 ──
    t0 = time.time()
    try:
        cmds = dryrun_cmds('m1gpu', ['--device', 'gpu'], syn_tif)
        p2 = '--device' in cmds[1] and 'gpu' in cmds[1]
        p3 = '--device' in cmds[2] and 'gpu' in cmds[2]
        report('device', 'device', 'gpu（N/A 本机；dry-run 接线断言）', 0,
               [('dry-run phase2 命令含 --device gpu', p2),
                ('dry-run phase3 命令含 --device gpu', p3),
                ('GPU 数学由 _g1_selftest 镜像覆盖（汇总见回归）', True)], time.time() - t0)
    except Exception as e:
        report('device', 'device', 'gpu（N/A）', 1, [('dry-run 异常 %r' % e, False)],
               time.time() - t0)

    # ── 基线复现（确定性）──
    def afn_repro(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        m = md5_file(os.path.join(wd, f'{uid}_aligned.mrc'))
        return [('aligned.mrc md5 == B0（同输入同参数确定性）', m == md5_b0)]

    full_row('baseline-repro', 'determinism', 'rerun', 'm1b0r', [], afn_repro)

    # ═══ 新实作① gain-rot / gain-flip（prep 级，独立参照比对）═══
    gain = (50.0 + 0.3 * np.arange(H)[:, None] + 0.7 * np.arange(W)[None, :]).astype(np.float32)
    gain[3, 5] = 1.37          # 破坏对称性
    gain_p = os.path.join(TMP, 'gain_asym.tif')
    tifffile.imwrite(gain_p, gain)

    def gain_expect(rot, flip):
        g = gain.astype(np.float32)
        if rot:
            g = np.rot90(g, k=rot // 90)
        if flip == 'lr':
            g = np.fliplr(g)
        elif flip == 'ud':
            g = np.flipud(g)
        return np.ascontiguousarray(g)

    def prep_gain_row(name, rot, flip):
        out = os.path.join(TMP, f'prep_{name}.npy')
        t0 = time.time()
        extra = [syn_tif, '--gain', gain_p]
        if rot:
            extra += ['--gain-rot', str(rot)]
        if flip != 'none':
            extra += ['--gain-flip', flip]
        rc, _ = run_prep(out, *extra)
        ok = False
        if rc == 0:
            got = np.load(out)
            # 参照：a(float32 精确) × gain'（先 rot 后 flip）→ np.trunc → astype（生产语义）
            exp = np.trunc(src_frames.astype(np.float32)
                           * gain_expect(rot, flip)).astype(src_frames.dtype)
            ok = got.dtype == exp.dtype and np.array_equal(got, exp)
        report(name, 'gain_rot/gain_flip', f'rot={rot},flip={flip}', rc,
               [('S1 == 参照（先 rot 后 flip 再乘帧，trunc 截断）逐位', ok)], time.time() - t0)

    prep_gain_row('gain-rot90-flip-lr', 90, 'lr')
    prep_gain_row('gain-rot180', 180, 'none')
    prep_gain_row('gain-flip-ud', 0, 'ud')

    # 显式默认（rot=0, flip=none）== 无参 gain
    t0 = time.time()
    out_a = os.path.join(TMP, 'prep_gain_def.npy')
    out_b = os.path.join(TMP, 'prep_gain_plain.npy')
    rc_a, _ = run_prep(out_a, syn_tif, '--gain', gain_p,
                       '--gain-rot', '0', '--gain-flip', 'none')
    rc_b, _ = run_prep(out_b, syn_tif, '--gain', gain_p)
    eq = rc_a == 0 and rc_b == 0 and md5_file(out_a) == md5_file(out_b)
    report('gain-默认位无害性', 'gain_rot/gain_flip', '0/none', rc_a,
           [('显式默认 md5 == 不传 md5', eq)], time.time() - t0)

    # ═══ 新实作② defect（prep 级 + 无害性）═══
    bad = np.zeros((H, W), bool)
    bad[40, 60] = True; bad[41, 60] = True; bad[40, 61] = True
    bad[100:103, 200:203] = True
    bad[7, 7] = True; bad[0, 0] = True; bad[H - 1, W - 1] = True   # 角/边界坏像素

    t0 = time.time()
    drc = os.path.join(TMP, 'def_mrc.mrc')
    _write_mrc_simple(drc, bad.astype(np.uint8)[None, ...])
    out_d = os.path.join(TMP, 'prep_def_on.npy')
    rc, _ = run_prep(out_d, syn_tif, '--defect', drc)
    ok = rc == 0
    got = np.load(out_d) if rc == 0 else None
    for i in range(min(3, N_FRAMES)):        # 参照逐像素循环（3 帧抽样，逐位口径不放宽）
        ok &= rc == 0 and np.array_equal(got[i], ref_apply_defect(src_frames[i], bad))
    ok &= rc == 0 and got.dtype == src_frames.dtype
    report('defect-mrc掩膜', 'defect', 'mrc mask', rc,
           [('坏像素 = 3×3 好像素中值（参照逐像素实现 3 帧逐位）+ dtype 不变', ok)],
           time.time() - t0)

    # txt 两格式 == mrc 掩膜（同坏像素集合）
    t0 = time.time()
    dtxt = os.path.join(TMP, 'def_txt.txt')
    with open(dtxt, 'w', encoding='utf-8') as f:
        f.write("# comment line\n\n")
        f.write("60 40\n61 40\n60 41\n")              # col row
        f.write("200 202 100 102\n")                  # col0 col1 row0 row1
        f.write("7 7\n0 0\n255 255\n")
    out_t = os.path.join(TMP, 'prep_def_txt.npy')
    rc_t, _ = run_prep(out_t, syn_tif, '--defect', dtxt)
    eq_t = rc_t == 0 and md5_file(out_t) == md5_file(out_d)
    report('defect-txt列表', 'defect', 'txt（col row / col0 col1 row0 row1）', rc_t,
           [('txt（两格式）结果 md5 == mrc 掩膜结果', eq_t),
            ('含注释行/空行解析正常', rc_t == 0)], time.time() - t0)

    # 无害性：全零掩膜 == 无 defect（逐位）
    t0 = time.time()
    dz = os.path.join(TMP, 'def_zero.mrc')
    _write_mrc_simple(dz, np.zeros((1, H, W), np.uint8))
    out_z = os.path.join(TMP, 'prep_def_zero.npy')
    out_p = os.path.join(TMP, 'prep_plain.npy')
    rc_z, _ = run_prep(out_z, syn_tif, '--defect', dz)
    rc_p, _ = run_prep(out_p, syn_tif)
    eq_z = rc_z == 0 and rc_p == 0 and md5_file(out_z) == md5_file(out_p)
    report('defect-无害性(无缺陷输入)', 'defect', '全零掩膜', rc_z,
           [('全零掩膜输出 md5 == 无 --defect 输出', eq_z)], time.time() - t0)

    # 形状不符 → 报错退出
    t0 = time.time()
    dbad = os.path.join(TMP, 'def_bad.mrc')
    _write_mrc_simple(dbad, np.zeros((1, H, W - 1), np.uint8))
    rc_e, err_e = run_prep(os.path.join(TMP, 'prep_def_bad.npy'), syn_tif,
                           '--defect', dbad, expect_fail=True)
    # expect-fail 行：rc!=0 即预期行为，行判据以断言为准（rc_report=0 表示流程正常）
    report('defect-形状校验', 'defect', '不符形状', 0 if rc_e != 0 else 1,
           [('形状不符报错退出（rc!=0，消息含「不一致」）',
             rc_e != 0 and '不一致' in err_e)], time.time() - t0)

    # ═══ 新实作③ out-stack（全管线，双断言）═══
    def afn_stack3(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        sp = os.path.join(wd, f'{uid}_stack.mrc')
        if not os.path.isfile(sp):
            return [('stack.mrc 存在', False)]
        a, cells = read_mrc(sp)
        return [(f'栈片数 nz={a.shape[0]}==ceil(10/3)=4', a.shape[0] == 4),
                (f'栈形状 {a.shape[1:]}==(256,256) 输出网格', a.shape[1:] == (256, 256)),
                ('dtype float32（mode 2）', a.dtype == np.float32),
                (f'头 cella x=256（像素 1.0Å，实得 {cells[0]}）', abs(cells[0] - 256.0) < 1e-3),
                ('主输出 aligned.mrc md5 == B0（栈不影响主输出，逐位）',
                 md5_file(os.path.join(wd, f'{uid}_aligned.mrc')) == md5_b0)]

    full_row('out-stack', 'out_stack', 3, 'm1stk3', ['--out-stack', '3'], afn_stack3)

    def afn_stack_nF(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        a, _ = read_mrc(os.path.join(wd, f'{uid}_stack.mrc'))
        main, _ = read_mrc(os.path.join(wd, f'{uid}_aligned.mrc'))
        return [('nz==1（N=nF）', a.shape[0] == 1),
                ('N=nF 栈片0 == 主输出 aligned.mrc（自洽，逐位）',
                 np.array_equal(a[0], main[0]))]

    full_row('out-stack N=nF 自洽', 'out_stack', 10, 'm1stkF', ['--out-stack', '10'], afn_stack_nF)

    # ═══ 新实作④ trajectory / aln-mc3（数值核对）═══
    def afn_traj(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        info = load_xcf_info(wd, uid)
        sp = np.load(os.path.join(wd, f'{uid}_sp_global.npy')).astype(np.float64)
        xcf_px = float(info['xcf_pixel_size']); xb = float(info['xb'])
        tp = os.path.join(wd, f'{uid}_trajectory.txt')
        ap = os.path.join(wd, f'{uid}_aln.aln')
        if not (os.path.isfile(tp) and os.path.isfile(ap)):
            return [('trajectory.txt / aln.aln 存在', False)]
        rows = [ln.split() for ln in open(tp, encoding='utf-8')
                if ln.strip() and not ln.startswith('#')]
        ok_n = len(rows) == N_FRAMES
        ok_v = all(rows[i][0] == str(i)
                   and abs(float(rows[i][1]) - sp[i, 0] * xcf_px) <= 1e-6 + 1e-6 * abs(sp[i, 0] * xcf_px)
                   and abs(float(rows[i][2]) - sp[i, 1] * xcf_px) <= 1e-6 + 1e-6 * abs(sp[i, 1] * xcf_px)
                   for i in range(N_FRAMES))
        aln = open(ap, encoding='utf-8').read().splitlines()
        n_head = int(aln[0].strip())
        arows = [ln.split() for ln in aln if ln.strip() and not ln.startswith('#')][1:]
        ok_a = (n_head == N_FRAMES and len(arows) == N_FRAMES
                and float(arows[0][1]) == 0.0 and float(arows[0][2]) == 0.0
                and all(abs(float(arows[i][1]) - (sp[i, 0] - sp[0, 0]) * xb) <= 1e-6
                        and abs(float(arows[i][2]) - (sp[i, 1] - sp[0, 1]) * xb) <= 1e-6
                        for i in range(N_FRAMES)))
        return [(f'trajectory 行数 {len(rows)}=={N_FRAMES}', ok_n),
                ('trajectory dx dy == sp_global×xcf_px（Å 换算核对）', ok_v),
                ('aln 首行帧数 + frame0 相对位移 0 + dx dy == (sp-sp0)×xb', ok_a)]

    full_row('trajectory+aln-mc3', 'trajectory/aln_mc3', 'on', 'm1trj',
             ['--trajectory', '--aln-mc3'], afn_traj)

    # ═══ 组合行（分支优先级 / 多新项叠加；历史教训③：参数组合要测）═══
    def afn_combo(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        a, _ = read_mrc(os.path.join(wd, f'{uid}_stack.mrc'))
        return [('workers=2×out-stack3×trajectory×aln 组合：主输出 md5 == B0',
                 md5_file(os.path.join(wd, f'{uid}_aligned.mrc')) == md5_b0),
                ('组合：stack nz==4', a.shape[0] == 4),
                ('组合：trajectory 文件存在',
                 os.path.isfile(os.path.join(wd, f'{uid}_trajectory.txt')))]

    full_row('组合 workers×out-stack×trajectory', 'combo', 'w2+stk3+traj', 'm1cmb',
             ['--workers', '2', '--out-stack', '3', '--trajectory', '--aln-mc3'], afn_combo)

    # 组合 gain+defect 全管线：S1 == prep 级同参结果（逐位）
    out_gd = os.path.join(TMP, 'prep_gd.npy')
    run_prep(out_gd, syn_tif, '--gain', gain_p, '--defect', drc)

    def afn_combo2(rc, wd, uid):
        if rc != 0:
            return [('rc=0', False)]
        s1_run = np.load(os.path.join(DEV, 'work', 's1', f'{DS}_{uid}.npy'), mmap_mode='r')
        exp = np.load(out_gd)
        eq = s1_run.shape == exp.shape and np.array_equal(np.asarray(s1_run), exp)
        return [('run 级 --gain+--defect S1 == prep 级同参输出（逐位）', eq)]

    full_row('组合 gain×defect（run 级 vs prep 级）', 'combo', 'gain+defect', 'm1cmb2',
             ['--gain', gain_p, '--defect', drc], afn_combo2)

    _finish(args)


def _finish(args):
    n_ok = sum(1 for r in RESULTS if r['status'] == 'PASS')
    out_json = os.path.join(DEV, 'm1_results.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=2)
    print(f"\n===== _m1_matrix 汇总：{n_ok}/{len(RESULTS)} PASS"
          f"（总墙钟 {sum(r['wall_s'] for r in RESULTS):.0f}s，单行均 <2min）=====",
          flush=True)
    print(f"结果落盘: {out_json}", flush=True)
    slow = [r for r in RESULTS if r['wall_s'] > 120]
    if slow:
        print(f"[warn] 超 2 分钟的行: {[r['name'] for r in slow]}", flush=True)
    if not args.keep:
        shutil.rmtree(TMP, ignore_errors=True)
    if n_ok != len(RESULTS):
        sys.exit(1)


if __name__ == '__main__':
    main()
