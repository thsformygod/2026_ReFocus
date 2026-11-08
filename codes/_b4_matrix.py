#!/usr/bin/env python3
""" _b4_matrix.py — Task32 棒 4：扩展性矩阵驱动（G1–G5，串行、单进程）。

用法：
  python _b4_matrix.py                 # 全部组，顺序 G1 G2 G4 G5 G3
  python _b4_matrix.py G2 G3           # 只跑指定组

产出（本目录）：
  b4_progress.log   逐组进度（START/END/判定，追加写）
  b4_results.json   每次运行的完整记录（每跑完一次即整体重写落盘）
  b4_assets/        G4 的 mode6 mrc / G5 的全 1.0 gain（生成一次复用）

判据（任务书 §4 + 棒 4 指令）：
  · 每次运行 rc=0 + 输出 mrc 形状 = (H//bin, W//bin)（H,W 取自共享 S1 缓存）；
  · ctf_cc 与「同样本默认参数 b3 B 臂基线」比，仅同 bin 内比较，|Δ|≤2e-4 不劣化；
    超 limit 如实记 REVIEW，不粉饰；b3 没有的 bin 组合记 NO_BASELINE（仅跑通+形状核验）。
  · G4/G5 另做逐字节 cmp（G5 必须 identical）。
评分口径：直接复用 _b3_compare.ctf_score（与 b3 基线同核同参，像素=raw_px×output_bin，
kv/cs/amp/B 按部），与 b3 基线同核同参。
"""
import os
import sys
import json
import time
import struct
import shutil
import hashlib
import filecmp
import subprocess
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
CODES = ROOT   # 本文件位于 Task33 codes/ 内（Task32 版位于仓库根、脚本内再进 codes/）
sys.path.insert(0, ROOT)
sys.path.insert(0, CODES)

import numpy as np          # noqa: E402
import tifffile             # noqa: E402
import _params              # noqa: E402
import _b3_compare          # noqa: E402  # 复用 ctf_score / mrc_loose_read（评分口径一致）

PY = _params.PY_LOCAL
P23RUN = os.path.join(CODES, 'p23_run.py')
ASSETS = os.path.join(ROOT, 'b4_assets')
PROGRESS = os.path.join(ROOT, 'b4_progress.log')
RESULTS = os.path.join(ROOT, 'b4_results.json')
THRESH = 2e-4

UIDS = ['0398', '0682', 'u1_3_63k_0005', 'groel_77-7_007']
DS = {u: _params.get(u)['dataset'] for u in UIDS}
S1 = {u: os.path.join(CODES, 'work', 's1', f"{DS[u]}_{u}.npy") for u in UIDS}
# b3 基线 = Task32 收口版 codes 的 b3 产物（旧输出名 S4_output 原样，只读）
B3_BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.dirname(ROOT)),
                                        'Task32_p23_integrate', 'codes'))
B3_MRC = {u: os.path.join(B3_BASE, 'work', 'b3', f"{DS[u]}_{u}", f"{u}_S4_output.mrc")
          for u in UIDS}

RESULTS_LIST = []


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + msg
    with open(PROGRESS, 'a', encoding='utf-8') as f:
        f.write(line + '\n')
    print(line, flush=True)


def save_results():
    with open(RESULTS, 'w', encoding='utf-8') as f:
        json.dump(RESULTS_LIST, f, ensure_ascii=False, indent=1)


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_baselines():
    """b3_cmp_*.json 的 ctf_b（B 臂 = 整合版默认参数）作为基线。"""
    base = {}
    for f in sorted(os.listdir(ROOT)):
        if f.startswith('b3_cmp_') and f.endswith('.json'):
            d = json.load(open(os.path.join(ROOT, f), encoding='utf-8'))
            base[f"{d['dataset']}_{d['uid']}"] = dict(
                ctf_cc=d['ctf_b']['ctf_cc'], bin=int(d['output_bin']),
                shape=d['ctf_b']['shape'], mrc=d['mrc_b'])
    return base


def run_p23(tag, uid, extra):
    """跑一次 p23_run（串行单进程），返回 (rc, wall_s, summary_dict|None)。"""
    wd = os.path.join(CODES, 'work', tag, f"{DS[uid]}_{uid}")
    os.makedirs(wd, exist_ok=True)
    cmd = [PY, '-u', P23RUN, '--uid', uid, '--tag', tag] + extra
    log(f"[{tag}] START uid={uid} extra={' '.join(extra) if extra else '(默认)'}")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                       errors='replace', cwd=CODES)
    dt = time.time() - t0
    with open(os.path.join(wd, 'b4_driver.log'), 'w', encoding='utf-8',
              errors='replace') as f:
        f.write('$ ' + ' '.join(cmd) + '\n\n--- stdout ---\n' + r.stdout)
        if r.stderr:
            f.write('\n--- stderr ---\n' + r.stderr)
    summ = None
    for ln in r.stdout.splitlines():
        if ln.startswith('[SUMMARY] '):
            summ = json.loads(ln[len('[SUMMARY] '):])
    log(f"[{tag}] END rc={r.returncode} wall={dt:.1f}s "
        f"phase2_s={summ.get('phase2_s') if summ else '?'} "
        f"phase3_s={summ.get('phase3_s') if summ else '?'}")
    return r.returncode, dt, summ


def score_and_check(rec, bin_):
    """mrc 存在性 + 形状核验 + ctf_cc 评分（像素=raw_px*bin）。就地补 rec。"""
    ds, uid = rec['ds'], rec['uid']
    mrc = os.path.join(CODES, 'work', rec['tag'], f"{ds}_{uid}", f"{uid}_aligned.mrc")
    rec['mrc'] = mrc
    if not os.path.isfile(mrc):
        rec['status'] = 'NO_MRC'
        rec['judge'] = 'FAIL'
        return
    g = _params.get(uid)
    img, apix_hdr = _b3_compare.mrc_loose_read(mrc)
    shape = [int(img.shape[0]), int(img.shape[1]), int(img.shape[2])]
    s1 = np.load(S1[uid], mmap_mode='r')
    H, W = int(s1.shape[1]), int(s1.shape[2])
    del s1
    exp = [1, H // bin_, W // bin_]
    rec['shape'] = shape[1:]
    rec['shape_expected'] = exp[1:]
    rec['shape_ok'] = (shape[1:] == exp[1:])
    sc = _b3_compare.ctf_score(mrc, g['raw_px'], g['kv'], g['cs'], bin_)
    rec['ctf_cc'] = sc['ctf_cc']
    rec['df'] = sc['df']
    rec['apix'] = sc['apix']
    rec['apix_header'] = sc['apix_header']
    if not rec['shape_ok']:
        rec['status'] = 'SHAPE_BAD'
        rec['judge'] = 'FAIL'
    else:
        rec['status'] = 'OK'


def judge_vs_baseline(rec, baseline):
    if baseline is not None and rec.get('status') == 'OK' and baseline['bin'] == rec['bin']:
        rec['baseline_ctf_cc'] = baseline['ctf_cc']
        rec['delta'] = rec['ctf_cc'] - baseline['ctf_cc']
        rec['judge'] = 'PASS' if abs(rec['delta']) <= THRESH else 'REVIEW(超限,需人工复核)'
    elif rec.get('status') == 'OK':
        rec['judge'] = 'NO_BASELINE(仅跑通+形状核验)'


# ─────────────────────────── G1 bin 交叉 ───────────────────────────
def group_g1(base):
    runs = [('0398', 2), ('0398', 1),
            ('u1_3_63k_0005', 4), ('u1_3_63k_0005', 1),
            ('groel_77-7_007', 4), ('groel_77-7_007', 2)]
    for i, (uid, b) in enumerate(runs, 1):
        tag = f"b4_g1_{i}_{uid.split('_')[0]}_bin{b}"
        rec = dict(group='G1_bin_cross', tag=tag, uid=uid, ds=DS[uid],
                   params=dict(output_bin=b), bin=b)
        rc, wall, summ = run_p23(tag, uid, ['--output-bin', str(b)])
        rec['rc'] = rc; rec['wall_s'] = round(wall, 1)
        if summ: rec['phase2_s'] = summ.get('phase2_s'); rec['phase3_s'] = summ.get('phase3_s')
        if rc == 0:
            score_and_check(rec, b)
        else:
            rec['status'] = 'RUN_FAIL'; rec['judge'] = 'FAIL'
        judge_vs_baseline(rec, base.get(f"{DS[uid]}_{uid}"))   # bin 不同 → NO_BASELINE
        RESULTS_LIST.append(rec); save_results()
        log(f"[{tag}] 判定={rec['judge']} ctf_cc={rec.get('ctf_cc')} 形状={rec.get('shape')}")


# ─────────────────────────── G2 group 参数 ───────────────────────────
def group_g2(base):
    cases = [('pgn2', ['--patch-group-n', '2'], dict(patch_group_n=2)),
             ('fgn2', ['--full-group-n', '2'], dict(full_group_n=2))]
    i = 0
    for short, extra, p in cases:
        for uid in UIDS:
            i += 1
            tag = f"b4_g2_{i}_{short}_{uid.split('_')[0]}"
            rec = dict(group='G2_group', tag=tag, uid=uid, ds=DS[uid],
                       params=p, bin=_params.get(uid)['output_bin'])
            rc, wall, summ = run_p23(tag, uid, extra)
            rec['rc'] = rc; rec['wall_s'] = round(wall, 1)
            if summ: rec['phase2_s'] = summ.get('phase2_s'); rec['phase3_s'] = summ.get('phase3_s')
            if rc == 0:
                score_and_check(rec, rec['bin'])
            else:
                rec['status'] = 'RUN_FAIL'; rec['judge'] = 'FAIL'
            judge_vs_baseline(rec, base.get(f"{DS[uid]}_{uid}"))
            RESULTS_LIST.append(rec); save_results()
            log(f"[{tag}] 判定={rec['judge']} ctf_cc={rec.get('ctf_cc')} "
                f"Δ={rec.get('delta')} 形状={rec.get('shape')}")


# ─────────────────────────── G3 patch_grid 3×3 ───────────────────────────
def group_g3(base):
    i = 0
    for uid in UIDS:
        i += 1
        tag = f"b4_g3_{i}_grid3_{uid.split('_')[0]}"
        rec = dict(group='G3_patch_grid_3x3', tag=tag, uid=uid, ds=DS[uid],
                   params=dict(patch_grid=[3, 3]), bin=_params.get(uid)['output_bin'])
        rc, wall, summ = run_p23(tag, uid, ['--patch-grid', '3', '3'])
        rec['rc'] = rc; rec['wall_s'] = round(wall, 1)
        if summ: rec['phase2_s'] = summ.get('phase2_s'); rec['phase3_s'] = summ.get('phase3_s')
        if rc == 0:
            score_and_check(rec, rec['bin'])
        else:
            rec['status'] = 'RUN_FAIL'; rec['judge'] = 'FAIL'
        judge_vs_baseline(rec, base.get(f"{DS[uid]}_{uid}"))
        RESULTS_LIST.append(rec); save_results()
        log(f"[{tag}] 判定={rec['judge']} ctf_cc={rec.get('ctf_cc')} "
            f"Δ={rec.get('delta')} 形状={rec.get('shape')}")


# ─────────────────────────── S1 临时挪开/恢复（G4/G5 用） ───────────────────────────
def hold_s1(uid):
    """把共享 S1 挪开，强制 phase1 真正执行（mrc 读取 / gain 应用才有被测到）。
    返回被挪开文件的路径；跑完必须 restore_s1。"""
    held = S1[uid] + '.b4hold'
    if os.path.exists(held):
        raise RuntimeError(f"残留 hold 文件 {held}，上次运行未恢复？")
    os.rename(S1[uid], held)
    return held


def restore_s1(uid, held, tag):
    """跑完后：新生成的 S1 移入该次 tag 目录留档（不删），原 S1 恢复回共享缓存位。
    返回 (regen_path|None, 对比信息 dict)。"""
    info = {}
    regen_dst = None
    if os.path.exists(S1[uid]):
        regen_dst = os.path.join(CODES, 'work', tag, f"{uid}_s1_regen.npy")
        os.rename(S1[uid], regen_dst)
    os.rename(held, S1[uid])          # 原件复位（共享缓存语义不变）
    if regen_dst:
        a_old = np.load(held if os.path.exists(held) else S1[uid], mmap_mode='r')
        a_new = np.load(regen_dst, mmap_mode='r')
        info['regen_shape'] = list(a_new.shape)
        info['regen_dtype'] = str(a_new.dtype)
        info['orig_shape'] = list(a_old.shape)
        info['orig_dtype'] = str(a_old.dtype)
        if a_new.shape == a_old.shape and a_new.dtype == a_old.dtype:
            info['regen_md5'] = md5_file(regen_dst)
            info['orig_md5'] = md5_file(S1[uid])
            info['regen_bytes_equal_orig'] = info['regen_md5'] == info['orig_md5']
            info['regen_values_equal_orig'] = info['regen_bytes_equal_orig']
        else:
            eq = (a_new.shape == a_old.shape and all(
                np.array_equal(np.asarray(a_new[i]).astype(np.uint32),
                               np.asarray(a_old[i]).astype(np.uint32))
                for i in range(a_old.shape[0])))
            info['regen_values_equal_orig'] = bool(eq)
        info['regen_saved_to'] = regen_dst
    return regen_dst, info


# ─────────────────────────── G4 mrc 输入通路 ───────────────────────────
def write_mrc_mode6_stream(src_tif, out_mrc):
    """流式把多帧 tif 转成 mode 6 (uint16) MRC 2014（头布局照 _b2_tests._write_mrc）。"""
    h = bytearray(1024)
    with tifffile.TiffFile(src_tif) as tf:
        n = len(tf.pages)
        p0 = tf.pages[0]
        H, W = p0.shape[-2], p0.shape[-1]
        struct.pack_into('<3i', h, 0, W, H, n)          # nx, ny, nz
        struct.pack_into('<i', h, 12, 6)                # mode = 6 (uint16)
        struct.pack_into('<3i', h, 24, W, H, n)         # mx, my, mz
        struct.pack_into('<3f', h, 36, 1.0, 1.0, 1.0)   # cella
        struct.pack_into('<3i', h, 64, 1, 2, 3)         # mapc, mapr, maps
        struct.pack_into('<i', h, 92, 0)                # nsymbt
        struct.pack_into('<3f', h, 196, 0.0, 0.0, 0.0)  # origin
        h[208:212] = b'MAP '
        h[212:216] = b'\x44\x41\x00\x00'                # machst little-endian
        struct.pack_into('<i', h, 220, 1)               # nlabl
        vmin, vmax = float('inf'), float('-inf')
        ssum, ssq = 0.0, 0.0
        cnt = 0
        with open(out_mrc, 'wb') as f:
            f.write(h)
            for i in range(n):
                a = tf.pages[i].asarray()
                if a.shape != (H, W):
                    a = a.reshape(H, W)
                u = a.astype(np.uint16)
                f.write(u.tobytes())
                vmin = min(vmin, float(u.min())); vmax = max(vmax, float(u.max()))
                ssum += float(u.astype(np.float64).sum()); ssq += float((u.astype(np.float64) ** 2).sum())
                cnt += u.size
                if i % 10 == 0 or i == n - 1:
                    print(f"  mrc转换 frame {i+1}/{n}", flush=True)
    mean = ssum / cnt
    rms = float(np.sqrt(max(ssq / cnt - mean * mean, 0.0)))
    with open(out_mrc, 'r+b') as f:
        head = bytearray(f.read(1024))
        struct.pack_into('<fff', head, 76, vmin, vmax, mean)
        struct.pack_into('<f', head, 216, rms)
        f.seek(0)
        f.write(head)
    return n, H, W


def ensure_mrc_asset():
    out = os.path.join(ASSETS, 'groel_77-7_007_mode6.mrc')
    if os.path.exists(out):
        return out
    os.makedirs(ASSETS, exist_ok=True)
    src = _params.get('groel_77-7_007')['tif_local']
    log(f"[G4] tif→mode6 mrc 转换开始: {os.path.basename(src)}")
    t0 = time.time()
    n, H, W = write_mrc_mode6_stream(src, out)
    log(f"[G4] 转换完成 {n} 帧 {H}x{W} 耗时 {time.time()-t0:.1f}s "
        f"大小 {os.path.getsize(out)/1e9:.2f} GB")
    # 读回自检：帧 0 与末帧逐元素等于 tif 源帧
    mrc = _mrc_read_read(out)
    with tifffile.TiffFile(src) as tf:
        ok0 = np.array_equal(np.asarray(mrc[0]), tf.pages[0].asarray())
        okN = np.array_equal(np.asarray(mrc[n - 1]), tf.pages[n - 1].asarray())
    del mrc
    log(f"[G4] 读回自检 frame0={ok0} frameN={okN}")
    if not (ok0 and okN):
        raise RuntimeError("mode6 mrc 读回自检失败")
    return out


def _mrc_read_read(path):
    import _mrc_read
    return _mrc_read.read_mrc(path)


def group_g4(base):
    uid = 'groel_77-7_007'
    tag = 'b4_g4_mrcin'
    mrc_asset = ensure_mrc_asset()
    rec = dict(group='G4_mrc_input', tag=tag, uid=uid, ds=DS[uid],
               params=dict(input=mrc_asset, input_mode=6),
               bin=_params.get(uid)['output_bin'])
    held = hold_s1(uid)
    try:
        rc, wall, summ = run_p23(tag, uid, ['--input', mrc_asset])
        rec['rc'] = rc; rec['wall_s'] = round(wall, 1)
        if summ: rec['phase2_s'] = summ.get('phase2_s'); rec['phase3_s'] = summ.get('phase3_s')
        if rc == 0:
            score_and_check(rec, rec['bin'])
        else:
            rec['status'] = 'RUN_FAIL'
    finally:
        _, s1info = restore_s1(uid, held, tag)
        rec['s1_regen_check'] = s1info
        log(f"[G4] S1 复位完成；regen 检查: {json.dumps(s1info, ensure_ascii=False)}")
    # 与同部 tif 输入（b3 B 臂）逐字节 cmp
    bmrc = base.get(f"{DS[uid]}_{uid}", {}).get('mrc', B3_MRC[uid])
    rec['byte_cmp_vs'] = bmrc
    if rec.get('status') == 'OK' and os.path.isfile(rec['mrc']):
        rec['byte_identical_vs_tif'] = bool(filecmp.cmp(rec['mrc'], bmrc, shallow=False))
        rec['judge'] = ('PASS(逐字节一致)' if rec['byte_identical_vs_tif']
                        else 'DIFF(与 tif 输入不同,需定位 phase1 或下游)')
    else:
        rec['judge'] = 'FAIL'
    RESULTS_LIST.append(rec); save_results()
    log(f"[{tag}] 判定={rec['judge']} ctf_cc={rec.get('ctf_cc')}")


# ─────────────────────────── G5 gain 全 1.0 无害性 ───────────────────────────
def group_g5(base):
    uid = 'groel_77-7_007'
    tag = 'b4_g5_gain1'
    os.makedirs(ASSETS, exist_ok=True)
    gain_p = os.path.join(ASSETS, 'gain_ones_11170.tif')
    if not os.path.exists(gain_p):
        s1 = np.load(S1[uid], mmap_mode='r')
        H, W = int(s1.shape[1]), int(s1.shape[2])
        del s1
        tifffile.imwrite(gain_p, np.ones((H, W), dtype=np.float32))
        log(f"[G5] 生成全 1.0 gain: {gain_p} ({H}x{W} float32)")
    rec = dict(group='G5_gain_ones', tag=tag, uid=uid, ds=DS[uid],
               params=dict(gain=gain_p), bin=_params.get(uid)['output_bin'])
    held = hold_s1(uid)
    try:
        rc, wall, summ = run_p23(tag, uid, ['--gain', gain_p])
        rec['rc'] = rc; rec['wall_s'] = round(wall, 1)
        if summ: rec['phase2_s'] = summ.get('phase2_s'); rec['phase3_s'] = summ.get('phase3_s')
        if rc == 0:
            score_and_check(rec, rec['bin'])
        else:
            rec['status'] = 'RUN_FAIL'
    finally:
        _, s1info = restore_s1(uid, held, tag)
        rec['s1_regen_check'] = s1info
        log(f"[G5] S1 复位完成；regen 检查: {json.dumps(s1info, ensure_ascii=False)}")
    bmrc = base.get(f"{DS[uid]}_{uid}", {}).get('mrc', B3_MRC[uid])
    rec['byte_cmp_vs'] = bmrc
    if rec.get('status') == 'OK' and os.path.isfile(rec['mrc']):
        rec['byte_identical_vs_b3'] = bool(filecmp.cmp(rec['mrc'], bmrc, shallow=False))
        s1_ok = rec.get('s1_regen_check', {}).get('regen_bytes_equal_orig')
        rec['judge'] = ('PASS(逐字节一致)' if rec['byte_identical_vs_b3'] and s1_ok
                        else 'DIFF/S1不一致(需人工复核)')
    else:
        rec['judge'] = 'FAIL'
    RESULTS_LIST.append(rec); save_results()
    log(f"[{tag}] 判定={rec['judge']} ctf_cc={rec.get('ctf_cc')}")


# ─────────────────────────── 主流程 ───────────────────────────
GROUPS = {'G1': group_g1, 'G2': group_g2, 'G3': group_g3,
          'G4': group_g4, 'G5': group_g5}


def main():
    sel = [a.upper() for a in sys.argv[1:]] or ['G1', 'G2', 'G4', 'G5', 'G3']
    for g in sel:
        if g not in GROUPS:
            raise SystemExit(f"未知组 {g}（可选 {'/'.join(GROUPS)}）")
    base = load_baselines()
    log(f"===== 棒 4 矩阵开始：组序 {sel}；基线 {len(base)} 部；阈值 |Δ|≤{THRESH} =====")
    for g in sel:
        log(f"───── 组 {g} 开始 ─────")
        try:
            GROUPS[g](base)
            log(f"───── 组 {g} 完成 ─────")
        except Exception:
            log(f"───── 组 {g} 异常退出 ─────\n{traceback.format_exc()}")
    n_pass = sum(1 for r in RESULTS_LIST if str(r.get('judge', '')).startswith('PASS'))
    n_review = sum(1 for r in RESULTS_LIST if 'REVIEW' in str(r.get('judge', '')))
    n_fail = sum(1 for r in RESULTS_LIST if r.get('judge') == 'FAIL')
    n_nb = sum(1 for r in RESULTS_LIST if str(r.get('judge', '')).startswith('NO_BASELINE'))
    log(f"===== 棒 4 矩阵结束：共 {len(RESULTS_LIST)} 次 = "
        f"PASS {n_pass} / NO_BASELINE {n_nb} / REVIEW {n_review} / FAIL {n_fail} =====")


if __name__ == '__main__':
    main()
