# p23v10_f25 — p23_v10 + devguard10 (phase2) + fuse-r 25 (phase3)

> 归档：2026-12-19，Task69 → Template。
> 本目录是 **p23_v10 的一个候选变体**，不是新的基线。默认参数仍逐位等价于 p23_v10；
> 只有显式加上下面的参数才是 p23v10_f25 行为。

## 1. 相对 p23_v10 的改动（仅两处）

### 1.1 phase2 — `--m4-dev-guard` 的 self-baseline 自洽选择

文件：`RefineCPU_phase2_run_02_v02_smooth_patch_fast.py`、`_m4_energy.py`

- `_m4_energy.py` 的 M4Scorer 新增 `baseline_mode`；`self` 模式把每带能量基线从
  “固定 min_ps_ref” 改为 `1.10 × 当前谱全带最小`（`SELF_GAMMA=1.10`）。
- phase2 先照 p23v10 原样跑 ref M4；从 ref 结果算
  `S_over_ref = S / sum(ref_min)` 与
  `ratio_sum = range(sp_global_ref) / range(sp_prior)`（x+y 跨度之和），
  前置条件为 `anchored==True & n_bands>=6 & S_over_ref>0.20 & ratio_sum<0.80`。
- pre 成立则用 self baseline 重跑 global M4；**仅当** `anchored==True` 且
  `dev_med(self) < dev_med(ref)` 时接受 self 的 global 解；否则回退 ref。
  patch baseline 与 global 的接受/回退一致。pre 不成立则只走 ref（等价于 v10）。
- 不使用数据集名/UID、不使用 mc3/csparc/unbend/warp 轨迹或 CTFFIND cc 做决定。
- 默认 `--m4-dev-guard` 关闭、`--m4-baseline ref`；关闭时与 p23_v10 相同。

### 1.2 phase3 — `--fuse-r 25` 的 PatchField 融合

文件：`RefineCPU_phase3_run_02_v02_fast.py`（即 Task69 `dev/phase3_fuser.py`）

- PatchField 的融合权重由 `exp(-100·d)` 改为 `exp(-25·d)`，仅此一个常数；
  `--fuse-r` 默认 100（= p23_v10 原行为）。
- 对全部数据集同一取值，没有按数据集分支。

## 2. 调用 p23v10_f25 的参数（在 p23_v10 原命令上追加）

```text
phase2 追加：
  --kernel-energy m4 --m4-baseline ref --m4-dev-guard \
  --m4-dev-min-bands 6 --m4-dev-sref-min 0.20 --m4-dev-ratio-max 0.8 \
  --m4-self-gamma 1.10
phase3 追加：
  --fuse-r 25
```

不传这些参数（尤其 `--m4-dev-guard` 与 `--fuse-r` 默认）仍是 p23_v10 原版行为。
实际跑通的完整驱动示例：`../Task69_p23v10_cycle/remote/r11_run.sbatch`（它调用本候选的等代码）。

## 3. 已有验证（全部在 Task69；本归档不改数字）

- 全新 V4-24（`devguard10` 单改，未叠 r25）：11170 12 片 mean **+0.00922**（9 accepted，9/9 正）；
  170sets 12 个 pre&ratio<.8 风险片全拒无负片；全 933 中全部 21 个可触发该候选的 170sets
  已直接检验，无 accepted 负片。
- V48 端到端组合（devguard10 + r25，47/48 出分）：
  11170 +0.00927（12/12 正，p=.000488）；10204 +0.00524（11/0 正，p=.000977）；
  170sets −0.00014（中性）；10655 −0.00055（n=11，不显著；缺 u1_3_63k_0035）。
- 未跑全 933；未达原始 §0 “四集都达到/接近当前最好”；是**当前候选**，不是已证明的全量最优。
  完整预注册与判定见 `../Task69_p23v10_cycle/最终报告_Task69.md`、`RELAY.md`。

## 4. 文件/哈希

14 个 .py（与 p23_v10 同名）+ README。哈希见 `manifest.sha256`。
两个改动文件：
- phase2 `RefineCPU_phase2_run_02_v02_smooth_patch_fast.py`
- phase3 `RefineCPU_phase3_run_02_v02_fast.py`
- `_m4_energy.py`（devguard 的 self 能量公式）
其余文件与 p23_v10 同名同内容。

## 5. 注意

- 本目录是 Template 归档，**不要修改**；新实验的副本/驱动放在新 Task 目录。
- 该候选由 933 的 D32/多轮 holdout 迭代开发而来；V48 复核不是全新 holdout。
  任何新实验应把它当“候选”而非基准，并保留 p23v10 对照可复现。
