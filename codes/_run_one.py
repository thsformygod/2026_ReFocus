#!/usr/bin/env python3
""" _run_one.py — 单部端到端驱动（Phase1 -> Phase2 -> Phase3），串行、单进程。

用法：
  python _run_one.py <dataset> [--tag run] [--search-pixel-size 2.0]
                     [--stride 16] [--block 512] [--skip-prep] [--only 2|3]
                     [--kernel-global template|beff] [--kernel-patch template|beff]
                     [--df-init auto|scan] [--beff-* ...]

★ 棒 4 新增：评分核开关（默认全 template+auto = `codes/` 落盘版行为，跑基线用）。
★ 只跑门内 4 部（_cfg.GATE）；不并发、不建进程池。
"""
import os, sys, json, time, argparse, subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cfg

PY = "/home/software/anaconda3/bin/python"
DEV = _cfg.DEV


def run(cmd, log_path, label):
    t0 = time.time()
    print(f"\n$ {' '.join(cmd)}", flush=True)
    with open(log_path, 'w', encoding='utf-8', errors='replace') as lg:
        lg.write("$ " + " ".join(cmd) + "\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             cwd=DEV, text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush()
            lg.write(line)
        p.wait()
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed rc={p.returncode} (see {log_path})")
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--tag', default='run')
    ap.add_argument('--search-pixel-size', type=float, default=None)
    ap.add_argument('--stride', type=int, default=16)
    ap.add_argument('--block', type=int, default=512)
    ap.add_argument('--field-dtype', type=str, default='float32', choices=['float64', 'float32'])
    ap.add_argument('--skip-prep', action='store_true')
    ap.add_argument('--only', type=int, default=0, help='0=两相都跑, 2=只 Phase2, 3=只 Phase3')
    ap.add_argument('--check-field', type=int, default=0)
    # ── 棒 4：评分核 ──
    ap.add_argument('--kernel-global', default='template', choices=['template', 'beff'])
    ap.add_argument('--kernel-patch', default='template', choices=['template', 'beff'])
    ap.add_argument('--df-init', default='auto', choices=['auto', 'scan'])
    ap.add_argument('--beff-nbins', type=int, default=3200)
    ap.add_argument('--beff-bin-mode', default='k', choices=['k', 'k2'])
    ap.add_argument('--beff-nsec', type=int, default=12)
    ap.add_argument('--beff-n-period', type=float, default=1.0)
    ap.add_argument('--beff-step-frac', type=float, default=0.25)
    ap.add_argument('--beff-zmin', type=float, default=2.0)
    ap.add_argument('--beff-guard', default='bad', choices=['raw', 'bad', 'clip'])
    ap.add_argument('--beff-guard-val', type=float, default=-1.0e3)
    ap.add_argument('--beff-band-lo', type=float, default=1.0 / 150.0)
    ap.add_argument('--beff-band-hi', type=float, default=0.25)
    # ── 棒 1：全帧离群帧检测 + 2×B 重对齐（默认 0 = 起点逐位行为）──
    ap.add_argument('--outlier-realign', type=int, default=0, choices=[0, 1])
    # ── 棒 4：patch 尺寸规则（默认 0 = 起点逐位行为）──
    ap.add_argument('--patch-size-rule', type=int, default=0, choices=[0, 1])
    # ★ 全量跑可选覆盖（默认 None = 沿用原行为，等价性基线不受影响）
    ap.add_argument('--uid', default=None, help='全量跑：覆盖 uid（GATE 外的 uid 必需）')
    ap.add_argument('--tif', default=None, help='全量跑：覆盖 Phase1 输入的 tif 路径')
    ap.add_argument('--raw-px', type=float, default=None)
    ap.add_argument('--kv', type=float, default=None)
    ap.add_argument('--cs', type=float, default=None)
    ap.add_argument('--output-bin', type=int, default=None)
    ap.add_argument('--patch-group-n', type=int, default=None,
                    help='每 patch 的帧分组数（默认 4；2 = 时域折半换 SNR）')
    # ── Task16 棒 1：能量核开关（默认 off = 与 v08 起点逐位一致）；棒 3：m4 = 先验锚定精修 ──
    ap.add_argument('--kernel-energy', default='off', choices=['off', 'm4'])
    ap.add_argument('--m4-anchor-mu', type=float, default=None,
                    help='透传 phase2 --m4-anchor-mu（None=用 phase2 默认）')
    args = ap.parse_args()

    # ★ 全量跑：先按 uid / 数据集解析，再逐项覆盖（原 _cfg.get 的既有语义不变）
    if args.uid:
        g = _cfg.get_by_ds(args.dataset) if args.dataset in getattr(_cfg, 'DATASETS', {}) \
            else _cfg.get(args.dataset)
        g['uid'] = args.uid
    else:
        g = _cfg.get(args.dataset)
    if args.tif:
        g['tif'] = args.tif
    if args.raw_px is not None:
        g['raw_px'] = args.raw_px
    if args.kv is not None:
        g['kv'] = args.kv
    if args.cs is not None:
        g['cs'] = args.cs
    if args.output_bin is not None:
        g['output_bin'] = args.output_bin
    ds, uid = g['dataset'], g['uid']
    wd = os.path.join(DEV, 'work', args.tag, f"{ds}_{uid}")
    s1dir = os.path.join(DEV, 'work', 's1')          # S1 与 tag 无关（原位深，可跨轮复用）
    os.makedirs(wd, exist_ok=True); os.makedirs(s1dir, exist_ok=True)
    C = _cfg.COMMON
    # group patch override (must sit after the C assignment, else it is wiped)
    if args.patch_group_n is not None:
        C = dict(C, patch_group_n=args.patch_group_n)
    s1 = os.path.join(s1dir, f"{ds}_{uid}.npy")
    sps = args.search_pixel_size if args.search_pixel_size is not None else C['search_pixel_size']

    rec = dict(dataset=ds, uid=uid, tag=args.tag, search_pixel_size=sps,
               stride=args.stride, block=args.block, field_dtype=args.field_dtype,
               kernel_global=args.kernel_global, kernel_patch=args.kernel_patch,
               kernel_energy=args.kernel_energy,
               df_init=args.df_init, beff_guard=args.beff_guard,
               outlier_realign=args.outlier_realign,
               workdir=wd, s1=s1)

    t_all = time.time()
    # ── Phase1 ──
    if not args.skip_prep and args.only in (0, 2):
        if os.path.exists(s1):
            print(f"[skip] S1 已存在: {s1}", flush=True); rec['phase1_s'] = None
        else:
            rec['phase1_s'] = round(run([PY, '-u', os.path.join(DEV, '_s1prep.py'), g['tif'], s1],
                                        os.path.join(wd, 'phase1.log'), 'phase1'), 1)

    # ── Phase2 ──
    if args.only in (0, 2):
        cmd = [PY, '-u', os.path.join(DEV, 'RefineCPU_phase2_run_02_v02_smooth_patch_fast.py'),
               uid, s1, wd,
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
        rec['phase2_s'] = round(run(cmd, os.path.join(wd, 'phase2.log'), 'phase2'), 1)

    # ── Phase3 ──
    if args.only in (0, 3):
        cmd = [PY, '-u', os.path.join(DEV, 'RefineCPU_phase3_run_02_v02_fast.py'),
               uid, s1,
               os.path.join(wd, f'{uid}_sp_global.npy'),
               os.path.join(wd, f'{uid}_sp_patch.npy'),
               os.path.join(wd, f'{uid}_patch_centers_xcf.npy'),
               wd,
               '--output-bin', str(g['output_bin']),
               '--pixel-size', str(g['raw_px']),
               '--multi-proc', '1',
               '--fft-workers', str(C['fft_workers']),
               '--stride', str(args.stride), '--block', str(args.block),
               '--field-dtype', args.field_dtype,
               '--check-field', str(args.check_field),
               '--no-intermediates']
        rec['phase3_s'] = round(run(cmd, os.path.join(wd, 'phase3.log'), 'phase3'), 1)

    if 'phase2_s' in rec and 'phase3_s' in rec:
        rec['time_s'] = round(rec['phase2_s'] + rec['phase3_s'], 1)
    rec['wall_s'] = round(time.time() - t_all, 1)
    if 'phase3_s' in rec:
        rec['mrc'] = os.path.join(wd, f'{uid}_S4_output.mrc')

    with open(os.path.join(DEV, 'work', args.tag, 'summary.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("\n[SUMMARY] " + json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
