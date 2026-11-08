#!/usr/bin/env python3
""" _b5_matrix.py — Task34 等价验证 + 本地加速比（串行、逐事件 log、逐次落盘 json）。

组（命令行可选，默认全部 E1 E2 S）：
  E1  workers=1 硬闸：p23_run --workers 1 全管线，输出 mrc 与 Task32 b3 基线
      （Task32_p23_integrate/codes/work/b3/<ds>_<uid>/<uid>_S4_output.mrc，默认参数）
      **逐字节 md5 一致**。
  E2  workers=N vs 单进程基线：--workers N 全管线，输出 mrc 对基线
      Pearson cc ≥ 0.999 + max|Δ| 记录 + ctf_cc 差 |Δ|≤2e-4 不劣化
      （复用 _b3_compare.ctf_score 口径：与基线同核同参，像素=raw_px×output_bin）。
      另附 sp_global/sp_patch 逐字节比对（预期一致，并行不改位移场）。
  S   加速比初测：无新运行，汇总 E1(w1)/E2(wN) 的 phase2/phase3/wall 计时表。
      本地核数有限，最终数字以 slurm 为准（任务书）；本表只入报告不设达标闸。

样本（默认）：groel_77-7_007 + 0398 两部（快）；argv 可加 u1_3_63k_0005（中等，可选）。
用法：
  python _b5_matrix.py                 # E1 E2 S，样本 = 0398 + groel
  python _b5_matrix.py E2 S            # 只跑指定组
  python _b5_matrix.py --workers 8     # E2 用 8 workers（默认 4）
  python _b5_matrix.py --uid u1_3_63k_0005   # 追加中等样本

产出：
  b5_progress.log   逐事件进度（START/END/判定，追加写）
  b5_results.json   每次运行的完整记录（每跑完一次即整体重写落盘）
重负载注意：整脚本预计 20–40 分钟（两部 × w1/wN 全管线），由监督者决定后台直跑，
不在代理进程树内执行。
"""
import os
import sys
import json
import time
import hashlib
import filecmp
import subprocess
import traceback
import argparse
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _params  # noqa: E402
import numpy as np  # noqa: E402

PY = _params.PY_LOCAL
P23RUN = os.path.join(HERE, 'p23_run.py')
PROGRESS = os.path.join(HERE, 'b5_progress.log')
RESULTS = os.path.join(HERE, 'b5_results.json')
THRESH_CC = 0.999
THRESH_CTF = 2e-4

# Task32 收口基线（只读）：b3 产物 = 三部默认参数 mrc（旧输出名 S4_output）
B32 = os.path.normpath(os.path.join(HERE, '..', '..', 'Task32_p23_integrate', 'codes'))
B3_DIR = os.path.join(B32, 'work', 'b3')

# 复用 Task33 的 _b3_compare（ctf_score 口径与 b3 基线同核同参；Task33 目录只读，仅 import）
_spec = importlib.util.spec_from_file_location(
    'b3_compare_ref',
    os.path.join(HERE, '..', '..', 'Task33_p23_standalone', 'codes', '_b3_compare.py'))
_b3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_b3)

UIDS = ['0398', 'groel_77-7_007']
DS = {u: _params.get(u)['dataset'] for u in UIDS}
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


def run_p23(tag, uid, extra):
    """跑一次 p23_run（串行单进程驱动），返回 (rc, wall_s, summary|None)。"""
    wd = os.path.join(HERE, 'work', tag, f"{DS[uid]}_{uid}")
    os.makedirs(wd, exist_ok=True)
    cmd = [PY, '-u', P23RUN, '--uid', uid, '--tag', tag] + extra
    log(f"[{tag}] START uid={uid} extra={' '.join(extra) if extra else '(默认)'}")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                       errors='replace', cwd=HERE)
    dt = time.time() - t0
    with open(os.path.join(wd, 'b5_driver.log'), 'w', encoding='utf-8',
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


def compare_mrc(mrc_new, mrc_base, g):
    """逐字节 + 逐像素（Pearson cc / max|Δ|）+ ctf_cc（_b3_compare 口径）。"""
    rep = dict(mrc_new=mrc_new, mrc_base=mrc_base)
    rep['byte_identical'] = bool(filecmp.cmp(mrc_new, mrc_base, shallow=False))
    rep['md5_new'] = md5_file(mrc_new)
    rep['md5_base'] = md5_file(mrc_base)
    a, _ = _b3.mrc_loose_read(mrc_base)
    b, _ = _b3.mrc_loose_read(mrc_new)
    if a.shape != b.shape:
        rep['error'] = f'shape mismatch {a.shape} vs {b.shape}'
        return rep
    af = a[0].astype(np.float64)
    bf = b[0].astype(np.float64)
    d = np.abs(af - bf)
    cc = float(np.corrcoef(af.ravel(), bf.ravel())[0, 1]) if (
        af.std() > 0 and bf.std() > 0) else (1.0 if np.array_equal(af, bf) else float('nan'))
    rep['pixel'] = dict(shape=list(a.shape), pearson_cc=cc,
                        max_abs=float(d.max()), mean_abs=float(d.mean()),
                        exact=bool(np.array_equal(af, bf)))
    sc_new = _b3.ctf_score(mrc_new, g['raw_px'], g['kv'], g['cs'], g['output_bin'])
    sc_base = _b3.ctf_score(mrc_base, g['raw_px'], g['kv'], g['cs'], g['output_bin'])
    rep['ctf_new'] = dict(ctf_cc=sc_new['ctf_cc'], df=sc_new['df'])
    rep['ctf_base'] = dict(ctf_cc=sc_base['ctf_cc'], df=sc_base['df'])
    rep['ctf_cc_delta'] = sc_new['ctf_cc'] - sc_base['ctf_cc']
    return rep


def cmp_sp_fields(tag, uid, base_wd):
    """sp_global / sp_patch 与基线逐字节（并行不应改位移场）。"""
    out = {}
    for name in ('sp_global', 'sp_patch'):
        f_new = os.path.join(HERE, 'work', tag, f"{DS[uid]}_{uid}", f'{uid}_{name}.npy')
        f_base = os.path.join(base_wd, f'{uid}_{name}.npy')
        if os.path.exists(f_new) and os.path.exists(f_base):
            out[name] = dict(identical=bool(filecmp.cmp(f_new, f_base, shallow=False)))
        else:
            out[name] = dict(identical=None, note='file missing')
    return out


# ─────────────────────────── E1 workers=1 硬闸 ───────────────────────────
def group_e1(workers_n, uids):
    for uid in uids:
        g = _params.get(uid)
        tag = f"b5_e1_{uid.split('_')[0]}_w1"
        rec = dict(group='E1_workers1_hard_gate', tag=tag, uid=uid, ds=DS[uid], workers=1)
        base_mrc = os.path.join(B3_DIR, f"{DS[uid]}_{uid}", f"{uid}_S4_output.mrc")
        rec['baseline_mrc'] = base_mrc
        rc, wall, summ = run_p23(tag, uid, ['--workers', '1'])
        rec['rc'] = rc
        rec['wall_s'] = round(wall, 1)
        if summ:
            rec['phase2_s'] = summ.get('phase2_s')
            rec['phase3_s'] = summ.get('phase3_s')
            rec['time_s'] = summ.get('time_s')
        mrc = os.path.join(HERE, 'work', tag, f"{DS[uid]}_{uid}", f"{uid}_aligned.mrc")
        if rc == 0 and os.path.isfile(mrc) and os.path.isfile(base_mrc):
            rec['md5_new'] = md5_file(mrc)
            rec['md5_base'] = md5_file(base_mrc)
            rec['byte_identical'] = rec['md5_new'] == rec['md5_base']
            rec['judge'] = 'PASS(逐位一致)' if rec['byte_identical'] else 'FAIL(md5 不一致)'
        else:
            rec['byte_identical'] = False
            rec['judge'] = 'FAIL(rc!=0 或 mrc 缺失)'
        RESULTS_LIST.append(rec)
        save_results()
        log(f"[{tag}] 判定={rec['judge']} md5={rec.get('md5_new')}")


# ─────────────────────────── E2 workers=N ───────────────────────────
def group_e2(workers_n, uids):
    for uid in uids:
        g = _params.get(uid)
        tag = f"b5_e2_{uid.split('_')[0]}_w{workers_n}"
        rec = dict(group='E2_workersN_vs_serial', tag=tag, uid=uid, ds=DS[uid],
                   workers=workers_n)
        base_mrc = os.path.join(B3_DIR, f"{DS[uid]}_{uid}", f"{uid}_S4_output.mrc")
        base_wd = os.path.join(B3_DIR, f"{DS[uid]}_{uid}")
        rec['baseline_mrc'] = base_mrc
        rc, wall, summ = run_p23(tag, uid, ['--workers', str(workers_n)])
        rec['rc'] = rc
        rec['wall_s'] = round(wall, 1)
        if summ:
            rec['phase2_s'] = summ.get('phase2_s')
            rec['phase3_s'] = summ.get('phase3_s')
            rec['time_s'] = summ.get('time_s')
        mrc = os.path.join(HERE, 'work', tag, f"{DS[uid]}_{uid}", f"{uid}_aligned.mrc")
        if rc == 0 and os.path.isfile(mrc) and os.path.isfile(base_mrc):
            rec['compare'] = compare_mrc(mrc, base_mrc, g)
            cc = rec['compare']['pixel']['pearson_cc']
            dmax = rec['compare']['pixel']['max_abs']
            dctf = rec['compare']['ctf_cc_delta']
            rec['byte_identical'] = rec['compare']['byte_identical']
            rec['sp_fields'] = cmp_sp_fields(tag, uid, base_wd)
            ok = (cc >= THRESH_CC and abs(dctf) <= THRESH_CTF
                  and rec['compare']['ctf_new']['ctf_cc']
                  >= rec['compare']['ctf_base']['ctf_cc'] - THRESH_CTF)
            rec['judge'] = ('PASS' + ('(且逐字节一致)' if rec['byte_identical'] else '')
                            if ok else
                            f"FAIL(cc={cc:.6f} max|Δ|={dmax:.3e} Δctf={dctf:.2e})")
        else:
            rec['judge'] = 'FAIL(rc!=0 或 mrc 缺失)'
        RESULTS_LIST.append(rec)
        save_results()
        cmp_ = rec.get('compare', {})
        log(f"[{tag}] 判定={rec['judge']} cc={cmp_.get('pixel', {}).get('pearson_cc')} "
            f"max|Δ|={cmp_.get('pixel', {}).get('max_abs')} "
            f"Δctf_cc={cmp_.get('ctf_cc_delta')}")


# ─────────────────────────── S 加速比汇总 ───────────────────────────
def group_s(workers_n, uids):
    by_uid = {}
    for r in RESULTS_LIST:
        by_uid.setdefault(r['uid'], {})[r['group']] = r
    log("───── S 本地加速比初测（wall=含 phase1 skip/IO；time=phase2+phase3）─────")
    log(f"{'uid':<18} {'w1 phase2/3/总(s)':<24} {'wN phase2/3/总(s)':<24} "
        f"{'加速比(总)':<10} {'N':<3}")
    rows = []
    for uid in uids:
        e1 = by_uid.get(uid, {}).get('E1_workers1_hard_gate')
        e2 = by_uid.get(uid, {}).get('E2_workersN_vs_serial')
        if not (e1 and e2):
            log(f"{uid:<18} (缺 E1/E2 记录，跳过)")
            continue
        t1 = e1.get('time_s'); tn = e2.get('time_s')
        sp = round(t1 / tn, 2) if (t1 and tn) else None
        row = dict(uid=uid, workers=workers_n,
                   w1=dict(phase2_s=e1.get('phase2_s'), phase3_s=e1.get('phase3_s'),
                           total_s=t1, wall_s=e1.get('wall_s')),
                   wN=dict(phase2_s=e2.get('phase2_s'), phase3_s=e2.get('phase3_s'),
                           total_s=tn, wall_s=e2.get('wall_s')),
                   speedup_total=sp)
        rows.append(row)
        log(f"{uid:<18} {e1.get('phase2_s')}/{e1.get('phase3_s')}/{t1!s:<8} "
            f"{e2.get('phase2_s')}/{e2.get('phase3_s')}/{tn!s:<8} "
            f"{sp!s:<10} {workers_n:<3}")
    rec = dict(group='S_local_speed', workers=workers_n, rows=rows,
               note='本地 12 逻辑核；最终数字以 chess slurm（Task58 协议）为准')
    RESULTS_LIST.append(rec)
    save_results()
    return rec


GROUPS = {'E1': group_e1, 'E2': group_e2, 'S': group_s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('groups', nargs='*', default=None,
                   help='组序（默认 E1 E2 S）')
    ap.add_argument('--workers', type=int, default=4,
                    help='E2 的并行 worker 数（默认 4；本地 12 逻辑核）')
    ap.add_argument('--uid', action='append', default=None,
                    help='追加样本 uid（可多次；默认 0398 + groel_77-7_007）')
    a = ap.parse_args()
    sel = [x.upper() for x in a.groups] if a.groups else ['E1', 'E2', 'S']
    uids = list(UIDS)
    if a.uid:
        for u in a.uid:
            if u not in uids:
                uids.append(u)
                DS[u] = _params.get(u)['dataset']
    for g in sel:
        if g not in GROUPS:
            raise SystemExit(f"未知组 {g}（可选 {'/'.join(GROUPS)}）")
    log(f"===== Task34 b5 开始：组序 {sel}；样本 {uids}；E2 workers={a.workers} =====")
    for g in sel:
        log(f"───── 组 {g} 开始 ─────")
        try:
            GROUPS[g](a.workers, uids)
            log(f"───── 组 {g} 完成 ─────")
        except Exception:
            log(f"───── 组 {g} 异常退出 ─────\n{traceback.format_exc()}")
    n_pass = sum(1 for r in RESULTS_LIST if str(r.get('judge', '')).startswith('PASS'))
    n_fail = sum(1 for r in RESULTS_LIST if str(r.get('judge', '')).startswith('FAIL'))
    log(f"===== Task34 b5 结束：共 {len(RESULTS_LIST)} 条记录 = PASS {n_pass} / FAIL {n_fail} =====")


if __name__ == '__main__':
    main()
