#!/usr/bin/env python3
""" p23_run.py — 单入口 CLI（uid 级端到端驱动，Phase1 -> Phase2 -> Phase3）。

定位：
  · 取代 _run_one.py 的 uid 查表驱动；**默认路径命令与回归夹具 _run_one.py 逐字一致**
    （含参数顺序、--no-intermediates、--score-mode current、beff 全家、
     kernel/beff/outlier-realign/patch-size-rule/kernel-energy/output-bin 默认取值）。
  · 参数唯一定义层见 _params.py（A 组接口 + C 组常数 + 数据集 + 环境解析）。
  · S1 命中即 skip（等价 _run_one.py:121-126 的 `[skip] S1 已存在` 语义）。
  · summary.jsonl 追加语义与 _run_one.py:187-189 一致（字段名不变）。
  · 回归夹具 _run_one.py / _cfg.py 为 Task32 集群版原样保留（用途见 README）。

用法：
  python p23_run.py --uid <uid> [--dataset <ds>] [--tag run] [--dry-run]
                    [--env local|cluster] [+ A 组全部参数可覆盖（None=用默认）]

示例：
  python p23_run.py --uid 0398                      # 本地（Win，C:/Python311）
  python p23_run.py --uid 00181 --env cluster       # 集群路径/解释器
  python p23_run.py --uid 0398 --dry-run            # 只打印三条命令，不执行
"""
import os
import sys
import json
import time
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _params

DEV = os.path.dirname(os.path.abspath(__file__))

# 输入面已接线（A 组）：gain/gain_rot/gain_flip/throw/skip —— 非默认值追加到
# phase1 命令（见 s1_extra_args）；默认值时一个 flag 都不追加（保 _b1_equiv 15/15）。
# [Task36] B 组占位参数已全部实作并接线：--defect → phase1（p23_prep）；
# --out-stack → phase3（p23_refine）；--trajectory/--aln-mc3 → phase2（p23_align）。
# 四项默认关闭时零追加（命令与 _run_one 夹具逐字一致，_b1_equiv 15/15 保持）。

# --gain-flip 占位值 -> p23_prep 语义（none|lr|ud）映射
GAIN_FLIP_MAP = {'h': 'lr', 'v': 'ud'}


def s1_extra_args(args):
    """A 组输入面参数非默认时追加到 phase1 命令（默认一个 flag 都不加）。"""
    extra = []
    if args.gain:
        extra += ['--gain', args.gain]
    if args.gain_rot != 0:
        extra += ['--gain-rot', str(args.gain_rot)]
    if args.gain_flip != 'none':
        if args.gain_flip == 'hv':
            raise SystemExit("[p23_run] --gain-flip hv 无对应 p23_prep 语义"
                             "（仅支持 none|lr|ud），拒绝执行")
        extra += ['--gain-flip', GAIN_FLIP_MAP.get(args.gain_flip, args.gain_flip)]
    if args.throw:
        extra += ['--throw', str(args.throw)]
    if args.skip:
        extra += ['--skip', str(args.skip)]
    if args.defect:
        extra += ['--defect', args.defect]      # [Task36] DefectFile/DefectMap
    return extra


def run(cmd, log_path, label):
    """与 _run_one.py:22-36 逐行同构（串行、单进程、日志落盘）。"""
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


def build_argparser():
    ap = argparse.ArgumentParser(
        prog='p23_run.py',
        description='p23 单入口：uid 级 Phase1->2->3；默认命令与 _run_one.py 夹具逐字一致。')
    # ── 定位 ──
    ap.add_argument('--uid', required=True, help='样本 uid（GATE 4 部 + SINGLE 1 部可直接解析）')
    ap.add_argument('--dataset', default=None,
                    help='数据集名（语义照 _run_one.py:84-89：在 DATASETS 中则按数据集取物理参数）')
    ap.add_argument('--env', default=None, choices=['local', 'cluster'],
                    help='环境解析（默认按 _params.detect_env：Win=local，其余=cluster）')
    ap.add_argument('--dry-run', action='store_true',
                    help='只打印将执行的三条命令（附 CMDJSON 行供回归比对），不执行、不写 summary')
    # ── 与 _run_one 同名同默认的驱动参数（保证逐字一致）──
    ap.add_argument('--tag', default=_params.RUNNER_DEFAULTS['tag'])
    ap.add_argument('--search-pixel-size', type=float, default=None)
    ap.add_argument('--stride', type=int, default=_params.A_DEFAULTS['stride'])
    ap.add_argument('--block', type=int, default=_params.A_DEFAULTS['block'])
    ap.add_argument('--field-dtype', default=_params.RUNNER_DEFAULTS['field_dtype'],
                    choices=['float64', 'float32'])
    ap.add_argument('--skip-prep', action='store_true')
    ap.add_argument('--only', type=int, default=0, help='0=两相都跑, 2=只 Phase2, 3=只 Phase3')
    ap.add_argument('--check-field', type=int, default=_params.RUNNER_DEFAULTS['check_field'])
    # ── 评分核开关（默认 = 落盘版行为）──
    ap.add_argument('--kernel-global', default=_params.A_DEFAULTS['kernel_global'],
                    choices=['template', 'beff'])
    ap.add_argument('--kernel-patch', default=_params.A_DEFAULTS['kernel_patch'],
                    choices=['template', 'beff'])
    ap.add_argument('--df-init', default=_params.RUNNER_DEFAULTS['df_init'], choices=['auto', 'scan'])
    ap.add_argument('--beff-nbins', type=int, default=_params.RUNNER_DEFAULTS['beff_nbins'])
    ap.add_argument('--beff-bin-mode', default=_params.RUNNER_DEFAULTS['beff_bin_mode'],
                    choices=['k', 'k2'])
    ap.add_argument('--beff-nsec', type=int, default=_params.RUNNER_DEFAULTS['beff_nsec'])
    ap.add_argument('--beff-n-period', type=float, default=_params.RUNNER_DEFAULTS['beff_n_period'])
    ap.add_argument('--beff-step-frac', type=float, default=_params.RUNNER_DEFAULTS['beff_step_frac'])
    ap.add_argument('--beff-zmin', type=float, default=_params.RUNNER_DEFAULTS['beff_zmin'])
    ap.add_argument('--beff-guard', default=_params.RUNNER_DEFAULTS['beff_guard'],
                    choices=['raw', 'bad', 'clip'])
    ap.add_argument('--beff-guard-val', type=float, default=_params.RUNNER_DEFAULTS['beff_guard_val'])
    ap.add_argument('--beff-band-lo', type=float, default=_params.RUNNER_DEFAULTS['beff_band_lo'])
    ap.add_argument('--beff-band-hi', type=float, default=_params.RUNNER_DEFAULTS['beff_band_hi'])
    ap.add_argument('--outlier-realign', type=int, default=_params.RUNNER_DEFAULTS['outlier_realign'],
                    choices=[0, 1])
    ap.add_argument('--patch-size-rule', type=int, default=_params.RUNNER_DEFAULTS['patch_size_rule'],
                    choices=[0, 1])
    ap.add_argument('--kernel-energy', default=_params.RUNNER_DEFAULTS['kernel_energy'],
                    choices=['off', 'm4'])
    ap.add_argument('--m4-anchor-mu', type=float, default=None,
                    help='透传 phase2 --m4-anchor-mu（None=不传，等价 _run_one；phase2 内建默认 0.5）')
    # ── A 组：数据集参数覆盖（None=按数据集）──
    ap.add_argument('--input', default=None, help='覆盖输入 tif/mrc 路径（默认按数据集）')
    ap.add_argument('--raw-px', type=float, default=None)
    ap.add_argument('--kv', type=float, default=None)
    ap.add_argument('--cs', type=float, default=None)
    ap.add_argument('--output-bin', type=int, default=None)
    ap.add_argument('--patch-group-n', type=int, default=None,
                    help='每 patch 帧分组数（默认 4；2 = 时域折半换 SNR）')
    # ── A 组：COMMON 覆盖（None=用 _params.COMMON = 现生产值）──
    ap.add_argument('--full-group-n', type=int, default=None)
    ap.add_argument('--g-rounds', type=int, default=None)
    ap.add_argument('--p-rounds', type=int, default=None)
    ap.add_argument('--patch-grid', type=int, nargs=2, default=None, metavar=('NX', 'NY'))
    ap.add_argument('--smooth-weight', type=float, default=None)
    ap.add_argument('--amp-contrast', type=float, default=None)
    ap.add_argument('--b-factor', type=float, default=None)
    ap.add_argument('--fft-workers', type=int, default=None)
    # ── A 组：现生产「不传参」项（None=不传，等价 _run_one；给值才追加到命令尾）──
    ap.add_argument('--phase-layer', default=None, choices=['pa', 'off'])
    ap.add_argument('--tc-init', default=None, choices=['indep', 'seq'])
    ap.add_argument('--tc-lam', type=float, default=None)
    ap.add_argument('--init-step', type=float, default=None)
    ap.add_argument('--min-step', type=float, default=None)
    # ── A 组：phase3 输出项（None=不传，等价 _run_one）──
    ap.add_argument('--gather-mode', default=None, choices=['int', 'bilinear'])
    ap.add_argument('--neg-clamp', type=int, default=None, choices=[0, 1])
    # ── 棒 2 输入面（已实作：非默认值追加到 phase1 命令；默认不追加任何 flag）──
    ap.add_argument('--gain', default=None, help='gain tif/mrc（默认空=不应用）')
    ap.add_argument('--gain-rot', type=int, default=_params.A_DEFAULTS['gain_rot'],
                    choices=[0, 90, 180, 270],
                    help='[Task36 语义写明] gain 旋转：gain 读取转 float32 后先 rot'
                         '（np.rot90 ×k，90/180/270），默认 0=不转')
    ap.add_argument('--gain-flip', default=_params.A_DEFAULTS['gain_flip'],
                    choices=['none', 'h', 'v', 'hv'],
                    help='[Task36 语义写明] gain 翻转：rot 之后、乘帧之前应用'
                         '（lr=fliplr / ud=flipud；h/v/hv 为 mc3 FlipGain 枚举兼容值，'
                         'h→lr、v→ud，hv 无对应 prep 语义=拒绝执行）。默认 none=不翻。'
                         '总语义：gain 读取后【先 rot 后 flip】再逐帧相乘，'
                         '整型输出 np.trunc 截断回原位深')
    ap.add_argument('--throw', type=int, default=_params.A_DEFAULTS['throw'],
                    help='丢最前 N 帧（默认 0）')
    ap.add_argument('--skip', type=int, default=_params.A_DEFAULTS['skip'],
                    help='每 N 帧丢一帧（通用运动校正语义，在 throw 之后序列上执行；默认 0）')
    # ── [Task34] 多进程加速开关（默认 1 = 原串行路径；=1 时不向 phase2/3 追加任何
    #    flag，命令与 _run_one 夹具逐字一致）──
    ap.add_argument('--workers', type=int, default=1,
                    help='[Task34] 并行 worker 数（phase2 候选/patch/fusion 并行 + '
                         'phase3 帧级多进程；各并行路径输出与单进程逐位一致）。默认 1 = 串行。'
                         '[Task37·五轮] --device gpu 时 phase2 已 host 化（决策链 = host），'
                         '故 workers 在此档同样 = 本机 host 并行度；phase3 的 GPU 帧上卡批'
                         '大小亦取该值')
    # ── [Task35] GPU 后端开关（默认 cpu = Task34 路径逐位不变；cpu 时零追加）──
    ap.add_argument('--device', default='cpu', choices=['cpu', 'gpu'],
                    help='[Task35/Task37·五轮] 执行设备：gpu = CuPy 后端，phase3 重建 GPU 化；'
                         'phase2 决策链默认全 host（与 cpu 逐位同源；实验档见 p23_align 的 '
                         '--gpu-xcf/--gpu-pa/--gpu-scan）。默认 cpu = Task34 行为逐位不变')
    # ── [Task37·五轮] phase2 分层后端（None = 不透传 = 默认 host，命令零追加）──
    ap.add_argument('--gpu-xcf', default=None, choices=['host', 'gpu'],
                    help='[Task37·五轮] 透传 phase2：XCF 谱栈构建后端（默认 host=逐位同源；'
                         'gpu=cuFFT 实验档）')
    ap.add_argument('--gpu-pa', default=None, choices=['host', 'gpu'],
                    help='[Task37·五轮] 透传 phase2：PA 相位层后端（默认 host；gpu=实验档）')
    ap.add_argument('--gpu-scan', default=None, choices=['host', 'gpu'],
                    help='[Task37·五轮] 透传 phase2：全帧搜索扫描后端（默认 host=逐位同源；'
                         'gpu=批量 cuFFT 实验/性能档，非逐位）')
    # ── [Task36] 原 B 组占位参数（已实作并接线；默认关闭 = 零追加 = 逐位不变）──
    ap.add_argument('--defect', default=None,
                    help='[Task36 实作] DefectFile/DefectMap（对标 mc3）：坏像素掩膜，'
                         'mrc（非零=坏像素）或 txt 坐标列表（col row / '
                         'col0 col1 row0 row1 含两端）；phase1 内 gain 之后、落盘前应用，'
                         '坏像素=3×3 邻域好像素中值替代；掩膜形状须与帧一致。默认空=不应用')
    ap.add_argument('--out-stack', type=int, default=0,
                    help='[Task36 实作] OutStack（对标 mc3 -OutStack 1 binZ）：对齐帧栈输出，'
                         '每 N 帧求和为 <uid>_stack.mrc 的一个切片（输出网格/dtype/头与主输出'
                         '一致）。N=0 关（默认，逐位不变）')
    ap.add_argument('--trajectory', action='store_true',
                    help='[Task36 实作] 输出 <uid>_trajectory.txt：每帧 frame dx dy，'
                         '单位 Å = XCF-px 位移 × xcf_px（= raw_px × xb）。默认关')
    ap.add_argument('--aln-mc3', action='store_true',
                    help='[Task36 实作] 输出 <uid>_aln.aln（mc3 OutAln 兼容文本：首行帧数，'
                         '其后每行 帧号 dx dy，raw-frame px、相对首帧）。默认关')
    return ap


def resolve_inputs(args):
    """数据集解析 + 覆盖合并（语义照 _run_one.py:84-109，逐支复刻；返回 (g, C, sps, tif)）。"""
    if args.dataset is not None and args.dataset in _params.DATASETS:
        g = _params.get_by_ds(args.dataset)
    elif args.dataset is not None:
        g = _params.get(args.dataset)
    else:
        g = _params.get(args.uid)
    g['uid'] = args.uid
    if args.input:
        g['tif'] = args.input
    if args.raw_px is not None:
        g['raw_px'] = args.raw_px
    if args.kv is not None:
        g['kv'] = args.kv
    if args.cs is not None:
        g['cs'] = args.cs
    if args.output_bin is not None:
        g['output_bin'] = args.output_bin

    # tif 解析：显式 --input > 数据集条目 tif；local 环境下远程路径自动映射到 DATA_ROOT
    tif = g.get('tif')
    if tif is None:
        # 与 _cfg.get_by_ds 相同：DATASETS 路径无 tif；尝试按 uid 反查 GATE/SINGLE
        try:
            tif = _params.get(args.uid)['tif']
        except KeyError:
            raise SystemExit(f"[p23_run] 无法确定输入 tif：请加 --input "
                             f"（dataset={args.dataset!r} uid={args.uid!r}）")
    env = args.env or _params.detect_env()
    if env == 'local' and tif.startswith('/'):
        tif = _params._local(g['dataset'], tif)
    g['tif'] = tif

    C = dict(_params.COMMON)
    if args.patch_group_n is not None:
        C = dict(C, patch_group_n=args.patch_group_n)   # 位置照 _run_one.py:105-107
    # A 组 COMMON 覆盖（_run_one 无此入口；None=不动 → 默认路径不变）
    for k, v in (('full_group_n', args.full_group_n), ('g_rounds', args.g_rounds),
                 ('p_rounds', args.p_rounds), ('smooth_weight', args.smooth_weight),
                 ('amp', args.amp_contrast), ('b_factor', args.b_factor),
                 ('fft_workers', args.fft_workers)):
        if v is not None:
            C[k] = v
    if args.patch_grid is not None:
        C['patch_grid'] = tuple(args.patch_grid)
    sps = args.search_pixel_size if args.search_pixel_size is not None else C['search_pixel_size']
    return g, C, sps


def build_cmds(args, g, C, sps):
    """构造三条命令（逐字复刻 _run_one.py:121-178 的 cmd 构造；dry-run 也走这里）。"""
    ds, uid = g['dataset'], g['uid']
    wd = os.path.join(DEV, 'work', args.tag, f"{ds}_{uid}")
    s1dir = os.path.join(DEV, 'work', 's1')          # S1 与 tag 无关（原位深，可跨轮复用）
    s1 = os.path.join(s1dir, f"{ds}_{uid}.npy")
    PY = _params.py_path(args.env)

    cmds = {}
    # ── Phase1（_run_one.py:121-126；S1 命中即 skip 的判定在调用侧）──
    # 棒 2：gain/gain_rot/gain_flip/throw/skip 非默认时追加（默认零追加，逐字不变）
    if not args.skip_prep and args.only in (0, 2):
        cmd = [PY, '-u', os.path.join(DEV, 'p23_prep.py'), g['tif'], s1]
        cmd += s1_extra_args(args)
        cmds['phase1'] = cmd
    # ── Phase2（_run_one.py:129-160，参数顺序逐字一致）──
    if args.only in (0, 2):
        cmd = [PY, '-u', os.path.join(DEV, 'p23_align.py'),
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
        # A 组扩展项（_run_one 不传 = phase2 内建默认；显式给值才追加，默认路径逐字不变）
        if args.phase_layer is not None:
            cmd += ['--phase-layer', args.phase_layer]
        if args.tc_init is not None:
            cmd += ['--tc-init', args.tc_init]
        if args.tc_lam is not None:
            cmd += ['--tc-lam', str(args.tc_lam)]
        if args.init_step is not None:
            cmd += ['--init-step', str(args.init_step)]
        if args.min_step is not None:
            cmd += ['--min-step', str(args.min_step)]
        # [Task34] workers>1 才追加（默认路径命令逐字不变）
        if args.workers != 1:
            cmd += ['--workers', str(args.workers)]
        # [Task35] 仅 gpu 时追加 --device（默认 cpu 零追加，_b1_equiv 15/15 保持）
        if args.device == 'gpu':
            cmd += ['--device', 'gpu']
        # [Task37·五轮] phase2 分层后端实验档（None=不透传=默认 host，零追加）
        if args.gpu_xcf is not None:
            cmd += ['--gpu-xcf', args.gpu_xcf]
        if args.gpu_pa is not None:
            cmd += ['--gpu-pa', args.gpu_pa]
        if args.gpu_scan is not None:
            cmd += ['--gpu-scan', args.gpu_scan]
        # [Task36] 轨迹输出（默认关零追加）
        if args.trajectory:
            cmd += ['--trajectory']
        if args.aln_mc3:
            cmd += ['--aln-mc3']
        cmds['phase2'] = cmd
    # ── Phase3（_run_one.py:164-178，参数顺序逐字一致）──
    if args.only in (0, 3):
        cmd = [PY, '-u', os.path.join(DEV, 'p23_refine.py'),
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
        if args.gather_mode is not None:
            cmd += ['--gather-mode', args.gather_mode]
        if args.neg_clamp is not None:
            cmd += ['--neg-clamp', str(args.neg_clamp)]
        # [Task34] workers>1 才追加（默认路径命令逐字不变）
        if args.workers != 1:
            cmd += ['--workers', str(args.workers)]
        # [Task35] 仅 gpu 时追加 --device（默认 cpu 零追加）
        if args.device == 'gpu':
            cmd += ['--device', 'gpu']
        # [Task36] OutStack（默认 0 零追加）
        if args.out_stack != 0:
            if args.out_stack < 0:
                raise SystemExit(f"[p23_run] --out-stack 必须 >= 0，得到 {args.out_stack}")
            cmd += ['--out-stack', str(args.out_stack)]
        cmds['phase3'] = cmd
    return cmds, wd, s1dir, s1


def main():
    args = build_argparser().parse_args()

    g, C, sps = resolve_inputs(args)
    cmds, wd, s1dir, s1 = build_cmds(args, g, C, sps)

    # ── dry-run：只打印，不执行、不建目录、不写 summary ──
    if args.dry_run:
        for name in ('phase1', 'phase2', 'phase3'):
            if name not in cmds:
                continue
            if name == 'phase1' and os.path.exists(s1):
                print(f"[skip] S1 已存在: {s1}", flush=True)
                continue
            print(f"$ {' '.join(cmds[name])}", flush=True)
            print("CMDJSON: " + json.dumps(cmds[name]), flush=True)
        return

    os.makedirs(wd, exist_ok=True); os.makedirs(s1dir, exist_ok=True)
    rec = dict(dataset=g['dataset'], uid=g['uid'], tag=args.tag, search_pixel_size=sps,
               stride=args.stride, block=args.block, field_dtype=args.field_dtype,
               kernel_global=args.kernel_global, kernel_patch=args.kernel_patch,
               kernel_energy=args.kernel_energy,
               df_init=args.df_init, beff_guard=args.beff_guard,
               outlier_realign=args.outlier_realign,
               workdir=wd, s1=s1)

    t_all = time.time()
    # ── Phase1（S1 命中即 skip，语义照 _run_one.py:121-126）──
    if 'phase1' in cmds:
        if os.path.exists(s1):
            print(f"[skip] S1 已存在: {s1}", flush=True); rec['phase1_s'] = None
        else:
            rec['phase1_s'] = round(run(cmds['phase1'],
                                        os.path.join(wd, 'phase1.log'), 'phase1'), 1)
    # ── Phase2 ──
    if 'phase2' in cmds:
        rec['phase2_s'] = round(run(cmds['phase2'],
                                    os.path.join(wd, 'phase2.log'), 'phase2'), 1)
    # ── Phase3 ──
    if 'phase3' in cmds:
        rec['phase3_s'] = round(run(cmds['phase3'],
                                    os.path.join(wd, 'phase3.log'), 'phase3'), 1)

    # ── summary（字段与 _run_one.py:181-189 完全一致，追加写）──
    if 'phase2_s' in rec and 'phase3_s' in rec:
        rec['time_s'] = round(rec['phase2_s'] + rec['phase3_s'], 1)
    rec['wall_s'] = round(time.time() - t_all, 1)
    if 'phase3_s' in rec:
        rec['mrc'] = os.path.join(wd, f"{g['uid']}_aligned.mrc")
    os.makedirs(os.path.dirname(os.path.join(DEV, 'work', args.tag, 'summary.jsonl')),
                exist_ok=True)
    with open(os.path.join(DEV, 'work', args.tag, 'summary.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("\n[SUMMARY] " + json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
