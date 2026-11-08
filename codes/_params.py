#!/usr/bin/env python3
""" _params.py — 参数唯一定义层（A 组接口 + C 组常数层 + 数据集配置 + 环境解析）。

定位：
  · A 组：必进接口参数，默认值 = 现生产行为（CLI 可覆盖；本文件给出默认面）。
  · C 组：常数层，冻结为常量不上 CLI；每条注释标注来源（现代码文件:行号）。
    「现代码」= 本目录（codes/）中的 p23 模块文件。
  · 数据集配置：GATE 4 部 + SINGLE 1 部，物理数值与 _cfg.py 逐项一致；
    tif 保留 _cfg 原值（集群路径），另派生本地路径 = DATA_ROOT/<dataset>/Movies/<同名文件>。
  · 环境解析：local（Win）= C:/Python311/python.exe；cluster = /home/software/anaconda3/bin/python
    （消灭 Win/集群两份 _cfg/_run_one 的 PY 硬编码差异；可用环境变量 P23_ENV 或显式参数覆盖）。

本文件只定义参数，不做任何 IO / 计算；被 p23_run.py / _b1_equiv.py 引用。
不得 import 本目录其余 15 个生产 .py 的可变状态。
"""
import os
import platform

# ─────────────────────────────────────────────────────────────────────────────
# 路径层
# ─────────────────────────────────────────────────────────────────────────────
DATA_ROOT = r"C:\Users\Administrator\Desktop\MotionPS_20260921\data"   # 本地数据根

PY_LOCAL = "C:/Python311/python.exe"                 # 本地 Win 解释器
PY_CLUSTER = "/home/software/anaconda3/bin/python"   # 与 _run_one.py:18 一致


def detect_env():
    """环境解析：显式环境变量 P23_ENV > platform 探测（Windows=local，其余=cluster）。"""
    e = os.environ.get("P23_ENV", "").strip().lower()
    if e in ("local", "cluster"):
        return e
    return "local" if platform.system() == "Windows" else "cluster"


def py_path(env=None):
    """按环境返回 PY 解释器路径（_run_one.py:18 硬编码值的参数化）。"""
    env = env or detect_env()
    return PY_CLUSTER if env == "cluster" else PY_LOCAL


# ─────────────────────────────────────────────────────────────────────────────
# 数据集配置（数值与 _cfg.py 逐项一致；tif 与 _cfg 原值相同，
#             tif_local = DATA_ROOT/<dataset>/Movies/<同名文件>，仅本地 env 使用）
# ─────────────────────────────────────────────────────────────────────────────
def _local(dataset, tif):
    return os.path.join(DATA_ROOT, dataset, "Movies", os.path.basename(tif))


# 来源：_cfg.py:26-40（GATE）
GATE = [
    dict(dataset="170sets", uid="0398",
         tif="/home/client/MotionCTF_20260530/inputs/0398.tif",
         tif_local=_local("170sets", "0398.tif"),
         raw_px=0.26, kv=300.0, cs=2.7, output_bin=4),
    dict(dataset="170sets", uid="0682",
         tif="/home/client/MotionCTF_20260530/inputs/0682.tif",
         tif_local=_local("170sets", "0682.tif"),
         raw_px=0.26, kv=300.0, cs=2.7, output_bin=4),
    dict(dataset="EMPIAR_10655", uid="u1_3_63k_0005",
         tif="/home/client/EMPIAR_data/EMPIAR_10655/Movie/u1_3_63k_0005.tif",
         tif_local=_local("EMPIAR_10655", "u1_3_63k_0005.tif"),
         raw_px=0.645, kv=200.0, cs=2.7, output_bin=2),
    dict(dataset="EMPIAR_11170", uid="groel_77-7_007",
         tif="/home/client/EMPIAR_data/EMPIAR_11170/Movies/"
                          "220726GroEL_1_15mgml_EGOx3month_H2Owash_77-7_007.tif",
         tif_local=_local("EMPIAR_11170", "220726GroEL_1_15mgml_EGOx3month_H2Owash_77-7_007.tif"),
         raw_px=0.868, kv=300.0, cs=2.7, output_bin=1),
]

# 永久单列（定性参考）：来源 _cfg.py:43-48（SINGLE_LIST）
SINGLE_LIST = [
    dict(dataset="EMPIAR_10204", uid="00181",
         tif="/home/client/EMPIAR_data/EMPIAR_10204/Movies/20170629_00181_frameImage.tif",
         tif_local=_local("EMPIAR_10204", "20170629_00181_frameImage.tif"),
         raw_px=0.885, kv=200.0, cs=1.4, output_bin=1,
         note="T05-7：B_eff 不可用于判据；Task06 永久单列"),
]

# 全量跑按数据集取物理参数：来源 _cfg.py:53-58（DATASETS；无 tif —— 与 _cfg 相同，
# 该路径下 tif 需由 uid 反查 GATE/SINGLE 或显式 --input 提供）
DATASETS = {
    "170sets":      dict(raw_px=0.26,  kv=300.0, cs=2.7, output_bin=4),
    "EMPIAR_10204": dict(raw_px=0.885, kv=200.0, cs=1.4, output_bin=1),
    "EMPIAR_10655": dict(raw_px=0.645, kv=200.0, cs=2.7, output_bin=2),
    "EMPIAR_11170": dict(raw_px=0.868, kv=300.0, cs=2.7, output_bin=1),
}

# 公共对齐参数：来源 _cfg.py:71-73（COMMON）
COMMON = dict(search_pixel_size=2.0, amp=0.07, b_factor=150.0,
              g_rounds=8, p_rounds=6, smooth_weight=0.5,
              full_group_n=1, patch_group_n=4, patch_grid=(5, 5), fft_workers=12)


def get(dataset_or_uid):
    """uid 优先取配置，退化按数据集名；再退化按 DATASETS 兜底（语义照 _cfg.py:76-93 逐支复刻）。"""
    for g in GATE:
        if g["uid"] == dataset_or_uid:
            return g
    for g in GATE:
        if g["dataset"] == dataset_or_uid:
            return g
    for g in SINGLE_LIST:
        if g["uid"] == dataset_or_uid:
            return g
    if dataset_or_uid in DATASETS:
        d = dict(DATASETS[dataset_or_uid])
        d['dataset'] = dataset_or_uid
        d['uid'] = None
        return d
    raise KeyError(dataset_or_uid)


def get_by_ds(dataset):
    """按数据集名取物理参数（语义照 _cfg.py:61-68；注意与 _cfg 一样不含 tif）。"""
    if dataset not in DATASETS:
        raise KeyError(dataset)
    d = dict(DATASETS[dataset])
    d['dataset'] = dataset
    d['uid'] = None
    return d


# ─────────────────────────────────────────────────────────────────────────────
# A 组参数面（任务书 §3 A 表；默认值 = 现生产行为）
# 说明列标注该默认值的现生产来源；`按数据集` 项由 GATE/SINGLE/DATASETS 提供。
# 注：phase_layer/tc_init/tc_lam/init_step/min_step 等在现生产 _run_one.py 中
#     **不传**（吃 phase2 内建默认，内建默认值与 A 表一致），故 p23_run 对它们
#     采用「None = 不传参」的等价语义；A_DEFAULTS 记录的是数值意义上的默认面。
# ─────────────────────────────────────────────────────────────────────────────
A_DEFAULTS = dict(
    # 输入
    input=None,               # 必填位：按数据集（GATE/SINGLE 的 tif/tif_local），CLI 可覆盖
    gain=None,                # 默认空 = 不应用（行为不变；棒 2 实作）
    gain_rot=0,               # 参数位预留，默认不转（棒 2 实作）
    gain_flip='none',         # 不翻（棒 2 实作）
    throw=0,                  # 帧数（棒 2 实作）
    skip=0,                   # 帧数（棒 2 实作）
    # 物理（按数据集；0398/0682: 0.26/300/2.7；10655: 0.645/200/2.7；11170: 0.868/300/2.7；10204: 0.885/200/1.4）
    raw_px=None, kv=None, cs=None,
    amp_contrast=0.07,        # _cfg.py:71 COMMON['amp']
    b_factor=150.0,           # _cfg.py:71 COMMON['b_factor']
    # 对齐
    search_pixel_size=2.0,    # _cfg.py:71 COMMON
    full_group_n=1,           # _cfg.py:73 COMMON（phase2 内建默认亦为 1，phase2:949）
    patch_group_n=4,          # _cfg.py:73 COMMON（注意 phase2 内建默认是 2，phase2:950 —— 现生产由 _run_one 显式传 4）
    g_rounds=8, p_rounds=6,   # _cfg.py:73 COMMON（phase2 内建默认同值，phase2:946-947）
    patch_grid=(5, 5),        # _cfg.py:73 COMMON（phase2 内建默认同值，phase2:965）
    smooth_weight=0.5,        # _cfg.py:73 COMMON（phase2 内建默认同值，phase2:961）
    m4_anchor_mu=0.5,         # phase2:555 M4_ANCHOR_MU_DEFAULT
    tc_lam=1.0,               # phase2:714 TC_LAM_DEFAULT
    phase_layer='pa',         # phase2:1002 内建默认（off+seq = v10 逐位；现生产不传 = pa）
    tc_init='indep',          # phase2:992 内建默认
    kernel_global='template', # _run_one.py:51 默认（= _cfg 落盘版行为）
    kernel_patch='template',  # _run_one.py:52 默认
    init_step=1.0,            # phase2:99 DEFAULT_INIT_STEP（= P23_v8:36 INIT_STEP）
    min_step=0.3,             # phase2:99 DEFAULT_MIN_STEP（= P23_v8:36 MIN_STEP）
    # 输出（output_bin 按数据集：170sets:4 / 10655:2 / 11170:1 / 10204:1）
    output_bin=None,
    gather_mode='bilinear',   # phase3:386 内建默认（现生产不传）
    neg_clamp=0,              # phase3:388 内建默认（现生产不传）
    stride=16,                # _run_one.py:44 默认
    block=512,                # _run_one.py:45 默认
    fft_workers=12,           # _cfg.py:73 COMMON['fft_workers']（phase2/3 内建默认 -1，现生产显式传 12）
    # [Task36] 原 B 组占位参数（已实作并接线；默认关闭 = 零追加 = 逐位不变）
    defect=None,              # 坏像素掩膜（mrc 非零=坏 / txt col row 或 col0 col1 row0 row1）
    out_stack=0,              # 对齐帧栈：每 N 帧求和一个 mrc（0=关）
    trajectory=0,             # <uid>_trajectory.txt（frame dx dy，Å=xcf-px×xcf_px）
    aln_mc3=0,                # <uid>_aln.aln（mc3 OutAln 兼容文本）
)

# beff / 驱动层显式默认（现生产 _run_one.py:54-63、65、67、78 的默认取值，p23_run 同值）
RUNNER_DEFAULTS = dict(
    tag='run',                # _run_one.py:42
    field_dtype='float32',    # _run_one.py:46
    check_field=0,            # _run_one.py:49
    df_init='auto',           # _run_one.py:53
    beff_nbins=3200,          # _run_one.py:54
    beff_bin_mode='k',        # _run_one.py:55
    beff_nsec=12,             # _run_one.py:56
    beff_n_period=1.0,        # _run_one.py:57
    beff_step_frac=0.25,      # _run_one.py:58
    beff_zmin=2.0,            # _run_one.py:59
    beff_guard='bad',         # _run_one.py:60
    beff_guard_val=-1.0e3,    # _run_one.py:61
    beff_band_lo=1.0 / 150.0, # _run_one.py:62
    beff_band_hi=0.25,        # _run_one.py:63
    outlier_realign=0,        # _run_one.py:65（默认 0 = 起点逐位行为）
    patch_size_rule=0,        # _run_one.py:67（默认 0 = 起点逐位行为）
    kernel_energy='off',      # _run_one.py:78（默认 off = 与 v08 起点逐位一致）
)

# B 组占位（任务书 §3 B 表，冻结取舍）
# [Task36] defect_file / out_stack 已实作并接线（见 A_DEFAULTS 尾部）；dose_weighting
#          维持全线禁（项目既定：等权目标线，禁区不动）。
B_PLACEHOLDERS = dict(
    defect_file='wired-in-Task36',   # 实作完成（A_DEFAULTS['defect']）
    dose_weighting=False,     # 全线禁（项目既定：等权目标线）
    out_stack='wired-in-Task36',     # 实作完成（A_DEFAULTS['out_stack']）
)


# ─────────────────────────────────────────────────────────────────────────────
# C 组常数层（任务书 §3 C 表：配置层内冻结，不上 CLI；要动 = 重开实验任务）
# 每条标注来源：现代码文件:行号（codes/ 逐字节复制自 Template/p23_v11）。
# ─────────────────────────────────────────────────────────────────────────────
# 评分核（p23_score.py）
SCORE_NBINS = 200             # p23_score:38  NBINS_FIXED = 200（固定 200 bins）
SCORE_F_LO = 1.0 / 150.0      # p23_score:39  F_LO_DEFAULT = 1.0/150.0（频率下限 150Å）
SCORE_F_HI = 1.0 / 4.0        # p23_score:40  F_HI_DEFAULT = 1.0/4.0（频率上限 4Å）
# df 搜索范围（p23_score:83-85，CTFCalculatorV28 默认字典）
DF_SEARCH_MIN = 1000.0        # p23_score:83  'defocus_search_min'
DF_SEARCH_MAX = 50000.0       # p23_score:84  'defocus_search_max'
DF_SEARCH_STEP = 50.0         # p23_score:85  'defocus_search_step'
# PA 七常数（p23_phase.py:38-43）
PA_W_COARSE = 8.0             # p23_phase.py:38  粗窗半径 px
PA_W_FINE = 1.0               # p23_phase.py:39  细窗半径 px
PA_Q_FLOOR = 5.0              # p23_phase.py:40  峰质量绝对底线（z-score）
PA_KAPPA_MED = 0.5            # p23_phase.py:41  帧级相对阈系数
PA_REF_GATE = 0.5             # p23_phase.py:42  ref 链链级比例门控
PA_NB_W = 64                  # p23_phase.py:43  白化径向 bin 数
# 迭代控制（p23_score:37）
STALE_LIMIT = 3               # p23_score:37  STALE_LIMIT = 3
MAX_ROUNDS = 12               # p23_score:37  MAX_ROUNDS = 12
REL_FREEZE_THRESH = 2e-5      # p23_score:37  REL_FREEZE_THRESH = 2e-5
# 补充登记（A 表引用的散乱常数；不上 CLI，仅备查）
PIXEL_A_DEAD = 1.040          # p23_score:36  PIXEL_A = 1.040（死值，被 --pixel-size 覆盖）
INIT_STEP_CORE = 1.0          # p23_score:36 INIT_STEP / p23_align.py:99 DEFAULT_INIT_STEP
MIN_STEP_CORE = 0.3           # p23_score:36 MIN_STEP / p23_align.py:99 DEFAULT_MIN_STEP
M4_ANCHOR_MU_CORE = 0.5       # p23_align.py:555 M4_ANCHOR_MU_DEFAULT
TC_LAM_CORE = 1.0             # p23_align.py:714 TC_LAM_DEFAULT
BEFF_K_LO = 1.0 / 150.0       # p23_beff.py:59 K_LO_DEF
BEFF_K_HI = 0.25              # p23_beff.py:60 K_HI_DEF

C_CONSTANTS = dict(
    score_nbins=SCORE_NBINS, f_lo=SCORE_F_LO, f_hi=SCORE_F_HI,
    df_search=(DF_SEARCH_MIN, DF_SEARCH_MAX, DF_SEARCH_STEP),
    pa=(PA_W_COARSE, PA_W_FINE, PA_Q_FLOOR, PA_KAPPA_MED, PA_REF_GATE, PA_NB_W),
    stale_limit=STALE_LIMIT, max_rounds=MAX_ROUNDS, rel_freeze_thresh=REL_FREEZE_THRESH,
)
