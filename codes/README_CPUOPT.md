# p23v10_f25_cpuopt — Task74 CPU 并行工程候选

基于 `Template/p23v10_f25` v1.0.0（commit `89e82f3`）的最小 CPU 并行移植；**不改变算法分支、最终参数、搜索步数/阈值、精度、RNG/种子语义或输出文件格式**，仅增加显式 CPU 并行。此目录是 Task74 工程候选，不自动替换论文 v6、Template 或公开 tag。

## 变更范围

仅两个文件新增代码（其余原包文件逐字节相同，见 `SOURCE_CHANGES.patch`）：

- `RefineCPU_phase2_run_02_v02_smooth_patch_fast.py`：新增 `--workers N`（默认1）。
  - N>1：phase2 4候选扫描（template/T2/ f25 M4 anchored）线程并行，scorer stats副本合并；per-patch搜索以 spawn 进程池并行，显式继承父进程光学参数与当前 f25 M4 `BASELINE_MODE`/`SELF_GAMMA`；fusion帧贡献线程计算、父进程按帧序累加。
- `RefineCPU_phase3_run_02_v02_fast.py`：新增 `--workers N`（默认1）。
  - N>1：帧级 spawn 进程池；子进程只读 mmap S1、独立 PatchField(含f25 `--fuse-r`) 与 RampCropped，返回单帧 cropped complex64；父进程有序 `imap` 按原帧序 `sum_freq +=`。子 FFT workers=`max(1, fft_workers//workers)`，只调批并行度不改单个变换序列。

`--workers 1` 或省略该参数（默认）不建池，保持原串行计算/输出路径；统计报告仅附加 `workers` 字段。数值/guard/输出名/头字段不变。

## 推荐调用（f25 final flags 不变）

在 Task73/Task74 协议原命令的 phase2 与 phase3 各显式加 `--workers 12`（其余参数逐字相同，phase2仍为 `--kernel-energy m4 --m4-baseline ref --m4-dev-guard --m4-dev-min-bands 6 --m4-dev-sref-min 0.20 --m4-dev-ratio-max 0.8 --m4-self-gamma 1.10`，phase3仍为 `--fuse-r 25`）。不传 flags 时仍是原 p23v10 legacy 默认行为。

## 验收摘要（详见 Task74 reports）

- E0：合成 phase2 3/3、phase3 3/3 全部bitwise。
- E1：14/14真片全部逐位 PASS（含Task73 r1/r2、11170 accepted self/preTrue-rejected、2045边界、零运动z0）。
- E2：Task73 40片，官方候选r1/r2共80次对原baseline全部逐位PASS；非目标预检80/80也全部PASS。
- E3：额外12/12分层真片同节点fresh原版对照逐位PASS（另有z0额外片）。
- 正式同机干净E5-2690v4三节点并发3：参考R_d=124.591/120.154/707.428/174.083s；候选C_d=124.903/73.347/471.270/163.737s；C/R=1.0025/0.6104/0.6662/0.9406，geomean0.7869。作者放宽硬门槛（<=1.20 & geo<=1.15）与拉伸（<=1.10 & geo<=1.05）均PASS；相对Task73 f25基线加速4.239×/2.670×/3.037×/2.199×。四集不全部严格≤R_d（170sets +0.25%），不冒报。

## 复现/权限

所有新证据在 Task74；原始 `Template`、Task58/70/73、v6未改。远端 `/home/client/Task74_p23v10_f25_CPU_accel/`；本地 `Task74_p23v10_f25_CPU_accel/reports/`。独立复核按 `reports/INDEPENDENT_REVIEW_INDEX.md`。
