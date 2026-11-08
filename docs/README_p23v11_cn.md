# p23 v11 生产版（CPU）使用说明

p23 运动校正生产版，Task32–36 整合定稿。单入口 `p23_run.py`，mrc/gain 双输入面，CPU/GPU 双后端（本包按 CPU 口径交付），`--kernel-energy m4` 生产口径全支持。本版已通过最终冒烟：四数据集各 3 部全新样本、CPU 版 12/12 零报错、与仲裁基线图像 cc=1.000。

## 1. 环境

- 集群：`/home/software/anaconda3/bin/python`（Python 3.11，numpy 已含）。
- CPU 路径无 GPU 依赖；磁盘需容纳 S1 缓存（约 2–4 GB/部，位于 `work/s1/`，可复用）。
- 本机（Windows）：`C:/Python311/python.exe` 自带 numpy 即可自检。

## 2. 目录结构

```
p23v11_生产版_cpu/
├── README_使用说明.md     ← 本文件
└── codes/                 ← 全部代码（p23_run.py 为唯一入口）
    ├── p23_run.py         运行入口：prep → phase2 → phase3 一条龙
    ├── p23_prep.py        阶段1：tif → S1 npy 缓存
    ├── p23_align.py       阶段2：位移搜索（全帧 + patch）
    ├── p23_refine.py      阶段3：gather 成像
    ├── _params.py         样本登记（GATE）与参数默认值
    ├── _m1_matrix.py      接口矩阵自检（合成数据，35 项）
    ├── _g1_selftest.py    GPU 镜像件数学自检（27 项，本机可跑）
    └── README.md          接口对照表 + 全参数默认值表
```

## 3. 快速开始

### 3.1 自检（本机 30 秒，无任何数据依赖）

```
cd codes
python _g1_selftest.py        # 预期：27/27 PASS
```

### 3.2 接口矩阵自检（合成数据，约 80 秒）

```
cd codes
python _m1_matrix.py          # 预期：35/35 PASS
```

### 3.3 单样本运行（集群，真实数据）

```
cd codes
/home/software/anaconda3/bin/python -u p23_run.py \
    --uid <样本uid> --tag <输出tag> \
    --device cpu --workers 12 \
    --kernel-energy m4 --trajectory
```

首次运行自动执行 prep（tif → S1 缓存，约 1–3 分钟/部）；S1 命中后每次运行约 2–6 分钟。

### 3.4 批量（slurm array，照抄 v11 口径）

```
sbatch --array=0-N%12 run_array_<数据集>.sh
```

参照 `_params.py` 的 GATE 登记格式为新样本补物理参数（dataset/uid/tif/raw_px/kv/cs/output_bin）。

## 4. 生产参数口径（与 p23v11 逐字对齐）

- **必带**：`--kernel-energy m4`（v11 生产口径，m4 + cross-correlation 平衡版）。
- 物理参数按数据集（`_params.py` GATE 登记）：

| 数据集 | raw_px (Å) | kv | cs (mm) | output_bin |
|---|---|---|---|---|
| 170sets | 0.26 | 300.0 | 2.7 | 4 |
| EMPIAR_10204 | 0.885 | 200.0 | 1.4 | 1 |
| EMPIAR_10655 | 0.645 | 200.0 | 2.7 | 2 |
| EMPIAR_11170 | 0.868 | 300.0 | 2.7 | 1 |

- 其余参数用默认值即 v11 口径（`--phase-layer pa`、`--tc-init indep` 为 argparse 默认，无需显式传）。
- `--workers 12`（CPU 集群推荐）；`--trajectory` 输出轨迹文件（推荐开启）。

## 5. 产物清单（`work/<tag>/<dataset>_<uid>/`）

| 文件 | 内容 |
|---|---|
| `<uid>_aligned.mrc` | 对齐后求和图像（主产物） |
| `<uid>_trajectory.txt` | 全局轨迹（frame dx dy，单位 Å） |
| `<uid>_sp_global.npy` / `_sp_patch.npy` | 全局/patch 位移（px） |
| `<uid>_stage2_report.json` / `_stage3_report.json` | 两阶段指标 |
| `<uid>_phase2_metrics.json` 等 | 计时与 kernel 统计 |

## 6. 最简可复现例子（新样本从零到产物）

以任意新 tif 为例（设路径 `/data/mymovie.tif`，物理参数属于 170sets 型）：

```
cd codes
# 1) 登记样本（编辑 _params.py，向 GATE 追加一条 dict，uid 取/movie 文件名）
#    dict(dataset='170sets', uid='mymovie', tif='/data/mymovie.tif',
#         tif_local='', raw_px=0.26, kv=300.0, cs=2.7, output_bin=4),
# 2) 一条命令出全部产物
/home/software/anaconda3/bin/python -u p23_run.py \
    --uid mymovie --tag demo --device cpu --workers 12 \
    --kernel-energy m4 --trajectory
# 3) 验收
cat work/demo/170sets_mymovie/mymovie_trajectory.txt   # 轨迹（40 行上下）
cat work/demo/170sets_mymovie/mymovie_stage3_report.json  # 成像指标
```

产物存在且 stage3_report 无 error 字段 = 运行成功。

## 7. 诊断工具

`P23_DEBUG_CK=1` 环境变量开启中间量校验和探针（逐步 md5 写入 `<workdir>/ck_<device>.jsonl`），用于两版本一致性诊断；默认关闭，零开销。

## 8. 已知边界

- EER 格式不支持（集群二进制限制）。
- `--kernel-global/--kernel-patch beff` 为封存状态（调用被拒绝并提示）。
- GPU 档见同目录 `../p23v11_生产版_gpu/`（与本包同源同验收，最终冒烟 12/12 与本包逐位一致）。
