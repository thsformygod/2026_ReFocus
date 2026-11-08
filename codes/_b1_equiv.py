#!/usr/bin/env python3
""" _b1_equiv.py — 命令等价回归：p23_run.py --dry-run 命令 vs _run_one.py 夹具旧命令重放，
按改名映射归一化后逐字 diff（Task33 改名适配版）。

方法：
  · 期望侧：把 _run_one.py main() 的 cmd 构造代码**逐行复制**到本脚本独立重放
    （_run_one.py:39-179，以「默认参数 + uid 作为 dataset 位置参数」运行，
     即 `python _run_one.py <uid>`；_cfg.get 按 uid 优先查表）。
    重放侧保留 _run_one.py 夹具的**旧文件名**（_s1prep.py 等）与旧输出名，
    作为旧命令基准（夹具语义，不改）。
  · 实际侧：subprocess 调 `python p23_run.py --uid <uid> --env cluster --dry-run`，
    解析其 CMDJSON 行（Task33 改名后的新文件名）。--env cluster 使 PY 与 tif 走
    _cfg 逐字原值（集群路径），与 _run_one 的硬编码一致；本地 env 的 tif 映射属
    环境差异，不在逐字比对范围。
  · 归一化：比对前把两侧命令中的文件名 token 按 RENAME_MAP（旧名→新名）归一，
    再逐字符 diff；归一化后全同才算过。归一化前后的差异行数均打印/计数。
  · 覆盖：GATE 4 部 + SINGLE 1 部 × 3 相 = 15 条命令。

用法：python _b1_equiv.py
"""
import os
import sys
import json
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cfg

DEV = os.path.dirname(os.path.abspath(__file__))
PY = "/home/software/anaconda3/bin/python"          # 与 _run_one.py:18 一致
UIDS = ["0398", "0682", "u1_3_63k_0005", "groel_77-7_007", "00181"]

# Task33 改名映射（旧名→新名；仅用于比对归一化，不改重放侧夹具语义）
RENAME_MAP = {
    '_s1prep.py': 'p23_prep.py',
    'RefineCPU_phase2_run_02_v02_smooth_patch_fast.py': 'p23_align.py',
    'RefineCPU_phase3_run_02_v02_fast.py': 'p23_refine.py',
    'RefineCPU_P23_v8_ablation_SNR_plus_02_v02.py': 'p23_score.py',
    '_m4_energy.py': 'p23_energy.py',
    '_beff_core.py': 'p23_beff.py',
    '_phase_align.py': 'p23_phase.py',
}


def normalize_cmd(cmd):
    """按 RENAME_MAP 归一化命令中的文件名 token（取 basename 匹配）。

    旧名 → 新名；新名（含全路径形式）→ 裸新名；其余 token 原样保留。
    两侧统一成裸新名，保证归一化对称且不掩盖其余差异。
    """
    new_names = set(RENAME_MAP.values())
    out = []
    for tok in cmd:
        base = os.path.basename(tok)
        if base in RENAME_MAP:
            out.append(RENAME_MAP[base])
        elif base in new_names:
            out.append(base)
        else:
            out.append(tok)
    return out


def replay_run_one_cmds(uid):
    """独立重放 _run_one.py main() 的 cmd 构造（逐行复制，未改任何逻辑）。

    等价于以默认参数运行：python _run_one.py <uid>
    （args.uid=None → g = _cfg.get(dataset=uid 字符串)；GATE/SINGLE 均按 uid 命中）
    """
    # _run_one.py:40-81 的默认参数（dataset=<uid>，其余全默认）
    args = argparse.Namespace(
        dataset=uid, tag='run', search_pixel_size=None, stride=16, block=512,
        field_dtype='float32', skip_prep=False, only=0, check_field=0,
        kernel_global='template', kernel_patch='template', df_init='auto',
        beff_nbins=3200, beff_bin_mode='k', beff_nsec=12, beff_n_period=1.0,
        beff_step_frac=0.25, beff_zmin=2.0, beff_guard='bad', beff_guard_val=-1.0e3,
        beff_band_lo=1.0 / 150.0, beff_band_hi=0.25,
        outlier_realign=0, patch_size_rule=0,
        uid=None, tif=None, raw_px=None, kv=None, cs=None, output_bin=None,
        patch_group_n=None, kernel_energy='off', m4_anchor_mu=None)

    # ↓↓↓ 以下逐行复制 _run_one.py:90-178（只保留 cmd 构造，去掉执行/计时/summary） ↓↓↓
    g = _cfg.get(args.dataset)                       # _run_one.py:89（uid 为 None 分支）
    ds, uid_ = g['dataset'], g['uid']                # _run_one.py:100
    wd = os.path.join(DEV, 'work', args.tag, f"{ds}_{uid_}")   # _run_one.py:101
    s1dir = os.path.join(DEV, 'work', 's1')          # _run_one.py:102
    C = _cfg.COMMON                                  # _run_one.py:104
    if args.patch_group_n is not None:               # _run_one.py:106-107
        C = dict(C, patch_group_n=args.patch_group_n)
    s1 = os.path.join(s1dir, f"{ds}_{uid_}.npy")     # _run_one.py:108
    sps = args.search_pixel_size if args.search_pixel_size is not None \
        else C['search_pixel_size']                  # _run_one.py:109

    cmds = []
    # ── Phase1（_run_one.py:121-126；此处无条件构造 cmd 供比对）──
    cmds.append([PY, '-u', os.path.join(DEV, '_s1prep.py'), g['tif'], s1])
    # ── Phase2（_run_one.py:130-160）──
    cmd = [PY, '-u', os.path.join(DEV, 'RefineCPU_phase2_run_02_v02_smooth_patch_fast.py'),
           uid_, s1, wd,
           '--pixel-size', str(g['raw_px']),
           '--search-pixel-size', str(sps),
           '--full-group-n', str(C['full_group_n']),
           '--patch-group-n', str(C['patch_group_n']),
           '--kv', str(g['kv']), '--cs-mm', str(g['cs']), '--amp', str(C['amp']),
           '--b-factor', str(C['b_factor']),
           '--g-rounds', str(C['g_rounds']), '--p-rounds', str(C['p_rounds']),
           '--fft-workers', str(C['fft_workers']),
           '--score-mode', 'current', '--smooth-weight', str(C['smooth_weight']),
           '--patch-grid', str(C['patch_grid'][0]), str(C['patch_grid'][1]),
           '--no-intermediates',
           '--kernel-global', args.kernel_global, '--kernel-patch', args.kernel_patch,
           '--df-init', args.df_init,
           '--beff-nbins', str(args.beff_nbins), '--beff-bin-mode', args.beff_bin_mode,
           '--beff-nsec', str(args.beff_nsec),
           '--beff-n-period', str(args.beff_n_period),
           '--beff-step-frac', str(args.beff_step_frac),
           '--beff-zmin', str(args.beff_zmin),
           '--beff-guard', args.beff_guard,
           '--beff-guard-val', str(args.beff_guard_val),
           '--beff-band-lo', str(args.beff_band_lo),
           '--beff-band-hi', str(args.beff_band_hi),
           '--outlier-realign', str(args.outlier_realign),
           '--patch-size-rule', str(args.patch_size_rule),
           '--kernel-energy', args.kernel_energy,
           '--output-bin', str(g['output_bin']),
           ]
    if args.m4_anchor_mu is not None:
        cmd += ['--m4-anchor-mu', str(args.m4_anchor_mu)]
    cmds.append(cmd)
    # ── Phase3（_run_one.py:165-178）──
    cmds.append([PY, '-u', os.path.join(DEV, 'RefineCPU_phase3_run_02_v02_fast.py'),
                 uid_, s1,
                 os.path.join(wd, f'{uid_}_sp_global.npy'),
                 os.path.join(wd, f'{uid_}_sp_patch.npy'),
                 os.path.join(wd, f'{uid_}_patch_centers_xcf.npy'),
                 wd,
                 '--output-bin', str(g['output_bin']),
                 '--pixel-size', str(g['raw_px']),
                 '--multi-proc', '1',
                 '--fft-workers', str(C['fft_workers']),
                 '--stride', str(args.stride), '--block', str(args.block),
                 '--field-dtype', args.field_dtype,
                 '--check-field', str(args.check_field),
                 '--no-intermediates'])
    # ↑↑↑ 复制结束（_run_one.py:178） ↑↑↑
    return cmds


def p23_dryrun_cmds(uid):
    """调 p23_run.py --dry-run，取三条命令（cluster env：PY/tif 与 _run_one 硬编码一致）。"""
    r = subprocess.run([sys.executable, os.path.join(DEV, 'p23_run.py'),
                        '--uid', uid, '--env', 'cluster', '--dry-run'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace',
                       cwd=DEV)
    if r.returncode != 0:
        raise RuntimeError(f"p23_run --dry-run failed rc={r.returncode}\n{r.stderr}")
    cmds = [json.loads(ln.split('CMDJSON:', 1)[1])
            for ln in r.stdout.splitlines() if ln.startswith('CMDJSON:')]
    if len(cmds) != 3:
        raise RuntimeError(f"p23_run --dry-run 应输出 3 条命令，实得 {len(cmds)}\n{r.stdout}")
    return cmds


def diff_cmd(a, b):
    """逐字符 diff：返回 None（全同）或首个差异位置说明。"""
    if a == b:
        return None
    sa, sb = ' '.join(a), ' '.join(b)
    i = 0
    while i < min(len(sa), len(sb)) and sa[i] == sb[i]:
        i += 1
    lo = max(0, i - 40)
    return (f"token数 {len(a)} vs {len(b)}；首个差异@char {i}：\n"
            f"    run_one: ...{sa[lo:i]}[{sa[i:i+60]}]\n"
            f"    p23_run: ...{sb[lo:i]}[{sb[i:i+60]}]")


def main():
    n_total = n_ok = 0
    n_raw_diff = 0
    fails = []
    for uid in UIDS:
        exp = replay_run_one_cmds(uid)
        act = p23_dryrun_cmds(uid)
        for ph, (e, a) in enumerate(zip(exp, act), start=1):
            n_total += 1
            d_raw = diff_cmd(e, a)
            if d_raw is not None:
                n_raw_diff += 1
                print(f"[RAW-DIFF] uid={uid} phase{ph}（归一化前）\n{d_raw}")
            d = diff_cmd(normalize_cmd(e), normalize_cmd(a))
            if d is None:
                n_ok += 1
                print(f"[OK]   uid={uid} phase{ph}  归一化后逐字一致"
                      f"{'（仅文件名差异，已按改名映射归一）' if d_raw is not None else ''}")
            else:
                fails.append((uid, ph, d))
                print(f"[DIFF] uid={uid} phase{ph}（归一化后仍有差异）\n{d}")
    print(f"\n===== 归一化前差异：{n_raw_diff}/{n_total} 条（应为全部文件名差异） =====")
    print(f"===== 比对结论（归一化后）：{n_ok}/{n_total} 条命令逐字一致 =====")
    if fails:
        sys.exit(1)


if __name__ == '__main__':
    main()
