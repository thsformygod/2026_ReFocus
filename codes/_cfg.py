#!/usr/bin/env python3
""" _cfg.py — 门内 4 部的运行参数（唯一事实来源）。

★ Task06 阶段 0 改动（相对 Task05/codes/_cfg.py，唯一改动 = 样本集）：
    门内 4 部 = 170sets/0398 + 170sets/0682 + EMPIAR_10655/u1_3_63k_0005 + EMPIAR_11170/groel_77-7_007
    依据：Task06 任务书 §3 R4「门内 0398/0682/10655/groel（0682 换入，00181 永久单列）」
    00181 移出 GATE（永久单列，只作定性），见文件末 SINGLE_LIST。
    get() 改为 **uid 优先**（因 170sets 有 2 部入门内，不能按数据集名派工）。
    raw_px / kV / Cs / output_bin / 全部公共参数 **与 Task05 逐项相同，一行未改**。

参数来源：
  · raw_px / kV / Cs / output_bin  ← data_20260921.md §1（四套的物理参数与四路共用 bin）
  · search_pixel_size 2.0 Å        ← 模板 README「各数据集参数参考」与模板正式调用示例
  · g_rounds 8 / p_rounds 6 / smooth 0.5 / patch 5x5 / amp 0.07 / b_factor 150
                                   ← 模板 README 的正式调用示例（一行未改）
"""
import os

DATA = "/home/client/MotionPS_20261002_p23_v10"   # 远程部署（2026-09-27）
TASK02 = os.path.join(DATA, "Task02")
# ★ 代码所在目录（自包含）：本文件被原样复制到 codes/ 后，一切 work 产物随之落到 codes/work/
DEV = os.path.dirname(os.path.abspath(__file__))
# 远程无 Task01/lib（_score_all.py 才读）；全量链路 Ph1/Ph2/Ph3 不依赖
TASK01_LIB = None

GATE = [
    dict(dataset="170sets", uid="0398",
         tif="/home/client/MotionCTF_20260530/inputs/0398.tif",
         raw_px=0.26, kv=300.0, cs=2.7, output_bin=4),
    dict(dataset="170sets", uid="0682",
         tif="/home/client/MotionCTF_20260530/inputs/0682.tif",
         raw_px=0.26, kv=300.0, cs=2.7, output_bin=4),
    dict(dataset="EMPIAR_10655", uid="u1_3_63k_0005",
         tif="/home/client/EMPIAR_data/EMPIAR_10655/Movie/u1_3_63k_0005.tif",
         raw_px=0.645, kv=200.0, cs=2.7, output_bin=2),
    dict(dataset="EMPIAR_11170", uid="groel_77-7_007",
         tif="/home/client/EMPIAR_data/EMPIAR_11170/Movies/"
                          "220726GroEL_1_15mgml_EGOx3month_H2Owash_77-7_007.tif",
         raw_px=0.868, kv=300.0, cs=2.7, output_bin=1),
]

# 永久单列（Task06 §3 R4 / 附录裁决）：不进 GATE、不参与 §4 判定，只作定性参考。
SINGLE_LIST = [
    dict(dataset="EMPIAR_10204", uid="00181",
         tif="/home/client/EMPIAR_data/EMPIAR_10204/Movies/20170629_00181_frameImage.tif",
         raw_px=0.885, kv=200.0, cs=1.4, output_bin=1,
         note="T05-7：B_eff 不可用于判据；Task06 永久单列"),
]

# ── 全量跑用：按数据集的物理参数表 ──
#    GATE 只收 4 部，全量（1067 部）里大量 uid 不在其中；EMPIAR_10204 更是完全
#    不在 GATE 而只在 SINGLE_LIST 里（且只有 00181 一部）。全量按数据集取参数。
DATASETS = {
    "170sets":      dict(raw_px=0.26,  kv=300.0, cs=2.7, output_bin=4),
    "EMPIAR_10204": dict(raw_px=0.885, kv=200.0, cs=1.4, output_bin=1),
    "EMPIAR_10655": dict(raw_px=0.645, kv=200.0, cs=2.7, output_bin=2),
    "EMPIAR_11170": dict(raw_px=0.868, kv=300.0, cs=2.7, output_bin=1),
}


def get_by_ds(dataset):
    """按数据集名取物理参数（全量跑用；不经过 GATE）。"""
    if dataset not in DATASETS:
        raise KeyError(dataset)
    d = dict(DATASETS[dataset])
    d['dataset'] = dataset
    d['uid'] = None
    return d


COMMON = dict(search_pixel_size=2.0, amp=0.07, b_factor=150.0,
              g_rounds=8, p_rounds=6, smooth_weight=0.5,
              full_group_n=1, patch_group_n=4, patch_grid=(5, 5), fft_workers=12)


def get(dataset_or_uid):
    """按 uid 优先取配置；退化时按数据集名取该数据集第一部（Task06 阶段 0 改）。"""
    for g in GATE:
        if g["uid"] == dataset_or_uid:
            return g
    for g in GATE:
        if g["dataset"] == dataset_or_uid:
            return g
    for g in SINGLE_LIST:
        if g["uid"] == dataset_or_uid:
            return g
    # ★ 全量跑兜底（纯追加；GATE / SINGLE_LIST 的既有分支一行未改）
    if dataset_or_uid in DATASETS:
        d = dict(DATASETS[dataset_or_uid])
        d['dataset'] = dataset_or_uid
        d['uid'] = None
        return d
    raise KeyError(dataset_or_uid)


def workdir(tag="run"):
    return os.path.join(DEV, "work", tag)
