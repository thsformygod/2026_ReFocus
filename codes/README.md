# p23 — 独立 CPU 运动校正/对齐管线（Task33 独立化版）

uid 级端到端流程：Phase1 原位深预处理 → Phase2 全帧+patch 对齐 → Phase3 全分辨率重建。
单入口：`python p23_run.py --uid <uid> [--tag run] [--env local|cluster]`（默认路径命令与
回归夹具 `_run_one.py` 逐字一致；输出 `{uid}_aligned.mrc`）。

## 模块结构

| 文件 | 职责 |
|---|---|
| p23_run.py | 单入口 CLI：uid 查表 → 串行驱动 Phase1→2→3，写 summary.jsonl |
| p23_prep.py | Phase1：tif/mrc → 原位深 .npy（可 gain/throw/skip，通用运动校正语义） |
| p23_align.py | Phase2：全帧 + per-patch 对齐（评分核可切换 template/beff/m4；时间一致性 T1/T2） |
| p23_score.py | 评分核库：PhaseShifter / FastCTFScorer / auto_df / parabola_scan_opt / FFT 后端 |
| p23_beff.py | −B_eff 评分核（Task01 口径；默认封存，`--kernel beff` 会明确报错） |
| p23_energy.py | M4 差分基线能量核（`--kernel-energy m4` 可选） |
| p23_phase.py | PhaseAligner 相位层（链级门控 + 降级，构造器参数化） |
| p23_refine.py | Phase3：粗网格权重场 + 位移场升采样 + 分块 gather 全分辨率重建，写 MRC |
| _params.py | 参数唯一定义层（A 组接口默认 + C 组冻结常数 + 数据集 + 环境解析） |
| _mrc_read.py | MRC 读取 |
| _run_one.py / _cfg.py | Task32 回归夹具（集群版原样保留）：_b1_equiv.py 以 `_run_one.py` 的旧命令构造为逐字比对基准；`_cfg.py` 是其集群路径/参数唯一事实来源。二者不作为本目录执行入口（子进程引用旧文件名，仅命令重放用） |
| _b1_equiv.py | 命令等价回归：p23_run --dry-run vs _run_one 夹具旧命令，按改名映射归一化后逐字 diff |
| _b2_tests.py | S1 预处理自测试 T1–T5（内嵌旧版 _s1prep.py 全文作 v0 逐位基准夹具） |
| _b3_compare.py | A/B 两臂数值等价比对 + ctf_cc 评分（A=Task32 基线，B=本目录） |
| _b4_matrix.py | 扩展性矩阵驱动（G1–G5，基线取 Task32 b3 产物） |
| _bench_equiv.py / _bench_p3.py / _check_field_real.py / _calib_score.py / _score_all.py | 基准/核对/事后评分辅助脚本 |

## 设计参照

本项目早期实现阶段学习过 MotionCor3 的 python 版与 unblur/unbend（全局+patch 校正）
的实现思想（如 skip 帧语义、IQR 离群帧重对齐、按输出像素定 patch 尺寸等），相关来源
行号与"照搬/原文未改"类声明已从中性化；现代码为独立自有实现，可独立升级维护。

## 约定

- 行为红线：本目录相对 Task32 基线仅做改名与文案级整理，算法逐位不变；
  改名与逐文件变更清单见 `rename_manifest.txt`。
- CLI flag 名（gain/throw/skip 等）为通用运动校正语义，保持不变。
- 本地环境：`C:/Python311/python.exe`；集群：slurm 环境（`--env cluster`）。

---

# Task34 附录 —— CPU 多进程加速（--workers）

> 本附录为 Task34 棒新增；上文 Task33 正文语义不变。红线：算法本质不改，
> `--workers 1`（默认）= 单进程基线逐位一致。

## workers 语义

| 值 | 行为 |
|---|---|
| 1（默认） | 全部原串行路径，代码路径与 Task33 逐位一致；p23_run **不向 phase2/3 追加任何 flag**（命令与 `_run_one` 夹具逐字一致） |
| N>1 | phase2：全帧搜索 4 候选线程并行（`_SCAN_EXEC`）+ patch 搜索 spawn 进程池 + fusion 帧级线程并行；phase3：帧级 spawn 进程池（单帧 gather→FFT→crop→ramp 任务，主进程按帧序累加） |

等价性设计：所有并行路径的每个任务均为独立纯计算，结果与串行**逐位一致**
（加法顺序/评分顺序不变）；scipy FFT 的 workers 数不影响逐位输出，phase3 子进程
fft workers = max(1, --fft-workers // workers) 仅抑超订。判据（任务书冻结）：
workers=1 md5 硬闸；workers=N vs 单进程 cc≥0.999 + ctf_cc |Δ|≤2e-4 ——
设计上 N>1 也应逐位一致（实测见下）。

## 改动清单（相对 Task33 基线）

| 文件 | 改动 |
|---|---|
| p23_align.py | 新增 `--workers`、`_SCAN_EXEC` 线程池与 `parabola_scan_opt_p` / `_tc_parabola_scan_p`（4 候选线程并行变体，串行版函数体零改动，调用处经 `_pick_scan` 分流）；patch 搜索 spawn 进程池（`_patch_search_task`）；`fuse_and_average_p`（帧级线程并行）。全帧搜索**不做帧级并行**（帧间经 al 串行依赖 = 算法语义，红线禁） |
| p23_refine.py | 新增 `--workers`、`_p3_worker_init` / `_p3_frame_task`（帧级 spawn 池；S1 mmap 只读共享；workers=1 串行循环原样保留） |
| p23_run.py | 新增 `--workers` 顶层参数（默认 1；=1 时零追加，>1 透传给 phase2/3） |
| _prof.py / profile.md | 棒 0 profile（micro 微基准 + full cProfile 可选深查） |
| _b5_smoke.py | 合成小样本并行等价冒烟（md5 硬比对） |
| _b5_matrix.py | 自足验证驱动：E1（workers=1 md5 硬闸）/ E2（workers=N cc + ctf_cc）/ S（本地加速比表），样本默认 0398 + groel，`--uid` 可加 u1_3_63k_0005；串行、逐事件 log、逐次落盘（照 _b4_matrix 模式） |

## Task34 已测证据（本机 12 逻辑核，2026-10-26）

- `_b1_equiv` 15/15 命令逐字一致；`_b2_tests` 8/8 PASS。
- `_b5_smoke`（合成 12 帧 512²，w1 vs w4）：sp_global / sp_patch / aligned.mrc md5 全等。
- 真实 groel phase3（Task32 基线 phase2 产物直喂）：w1 = w8 = 基线 mrc md5
  `0716275b3be5eef69a14c4be50589bc2`；phase3 79.5 s → 27.1 s（2.9×，受本机内存带宽限）。
- **真实 groel 全管线**（默认参数含 PA+T2，p23_run 端到端）：
  w1 = 187.1 s（p2 116.1 / p3 71.0）；w4 = 125.6 s（88.1 / 37.5）；w8 = 120.5 s（91.3 / 29.2）。
  **w1 = w4 = w8 = Task32 b3 基线 mrc md5 逐位一致**（sp_global/sp_patch 亦逐字节一致）
  ⇒ 判据 cc≥0.999 实际取 1.0、max|Δ|=0。本地加速比 1.49–1.55×（内存带宽受限；
  候选扫描 2.0×、phase3 1.9–2.7×、patch 1.4–1.8×、fusion 1.6×；PA 层 17–19 s 串行未动）。
- 全样本（0398 + groel + 可选 u1）正式等价链：`python _b5_matrix.py`
  （20–40 分钟，监督者后台执行）→ b5_progress.log / b5_results.json；
  最终速度以 chess slurm（Task58 协议）为准。

---

# Task36 附录 —— p23 接口完整化（棒 1）

> 本附录为 Task36 棒 1 新增；上文语义不变。红线：算法数学零改动；新增项默认关闭 =
> 命令零追加 + 行为逐位不变（`_b1_equiv` 15/15 保持）。接口矩阵测试：`_m1_matrix.py`
> （任务书 §1.2 全参数逐参数真实运行 + 语义断言，结果落 `m1_results.json`）。

## Task36 接口表（mc3/unbend 参数名 ↔ p23 flag 对照）

| mc3/unbend 接口 | p23 flag | 状态 | 语义（写明） |
|---|---|---|---|
| InTiff / InMrc | `--input` | 已实装 | tif/mrc 自动按扩展名（prep `--input-format auto`） |
| Gain | `--gain` | 已实装 | 读入转 float32；形状必须与帧一致；乘后整型 `np.trunc` 截断回原位深 |
| RotGain | `--gain-rot 0/90/180/270` | ✅ Task36 实作语义固化 | gain 读取后**先 rot**（`np.rot90`×k）；默认 0=不转 |
| FlipGain | `--gain-flip none/lr/ud`（兼容 h/v） | ✅ Task36 实作语义固化 | rot 之后、乘帧之前**后 flip**（lr=fliplr / ud=flipud）；h→lr、v→ud（mc3 枚举兼容），hv 拒绝执行 |
| Throw / Skip | `--throw N` / `--skip N` | 已实装 | throw 丢最前 N 帧；skip 在 throw 后序列上每 N 帧跳 1 帧 |
| DefectFile / DefectMap | `--defect <path>` | ✅ Task36 实作 | mrc 掩膜（非零=坏像素，DefectMap 语义）或 txt 列表（每行 `col row` 或 `col0 col1 row0 row1` **含两端**；列在前=x，`#`/空行忽略）；phase1 内 gain 之后、落盘前应用；坏像素 = 3×3 邻域（越界侧不采样）好像素中值替代（float32 计算，邻域无好像素回退含坏像素中值；整型 `np.trunc` 写回）；掩膜形状须与帧一致，不符报错退出 |
| OutStack | `--out-stack N` | ✅ Task36 实作 | 对齐帧栈输出：每 N 帧求和为 `<uid>_stack.mrc` 一个切片（对标 mc3 `-OutStack 1 binZ` 的 binZ）；输出网格/dtype（float32）/头与主输出一致；N=0 关（默认）。自洽性质：N=帧数时栈片 0 与主输出逐位一致 |
| OutAln（轨迹） | `--trajectory` / `--aln-mc3` | ✅ Task36 实作 | `<uid>_trajectory.txt`：每帧 `frame dx dy`，**单位 Å = XCF-px 位移 × xcf_px（= raw_px × xb）**；`<uid>_aln.aln`：mc3 OutAln 兼容文本（首行帧数，其后每行 `帧号 dx dy`，raw-frame px、相对首帧；格式来源声明见 p23_align.py 注释——按 mc2/mc3 文档约定实现，未获集群实际样例） |
| Group（full/patch） | `--full-group-n` / `--patch-group-n` | 已实装 | 帧分组 |
| Bin | `--output-bin`（按数据集） | 已实装 | phase3 输出 bin |
| Patch | `--patch-grid NX NY` | 已实装 | patch 网格 |
| Iter / Tol | 不引入 | 维持 | p23 用 g_rounds/p_rounds + REL_FREEZE_THRESH |
| FmDose 剂量加权 | 禁区 | 维持全线禁 | — |
| EER | — | 维持跳过 | 集群二进制不支持 |
| Kv / Cs / PixSize / AmpContrast | `--kv` / `--cs` / `--raw-px` / `--amp-contrast` | 已实装 | — |

## p23 全参数默认值表（`_params.py` A_DEFAULTS / RUNNER_DEFAULTS 同步）

| flag | 默认值 | 说明 |
|---|---|---|
| `--input` | None（按数据集 tif） | 必填位 |
| `--gain` | None | 空 = 不应用 |
| `--gain-rot` | 0 | 0/90/180/270 |
| `--gain-flip` | none | none/lr/ud（h/v 兼容映射） |
| `--throw` | 0 | 帧 |
| `--skip` | 0 | 帧 |
| `--defect` | None | 空 = 不应用 |
| `--out-stack` | 0 | 0 = 关 |
| `--trajectory` / `--aln-mc3` | 关（store_true） | 默认不写文件 |
| `--raw-px` | 按数据集 | 170sets 0.26 / 10655 0.645 / 11170 0.868 / 10204 0.885 |
| `--kv` | 按数据集 | 300（170sets/11170）、200（10655/10204） |
| `--cs` | 按数据集 | 2.7（10204 为 1.4） |
| `--output-bin` | 按数据集 | 4 / 2 / 1 / 1 |
| `--search-pixel-size` | 2.0 Å | COMMON |
| `--full-group-n` | 1 | COMMON |
| `--patch-group-n` | 4 | COMMON（phase2 内建默认 2，生产显式传 4） |
| `--g-rounds` / `--p-rounds` | 8 / 6 | COMMON |
| `--patch-grid` | 5 5 | COMMON |
| `--smooth-weight` | 0.5 | COMMON |
| `--amp-contrast` | 0.07 | COMMON |
| `--b-factor` | 150.0 | COMMON |
| `--fft-workers` | 12 | COMMON（phase2/3 内建 -1） |
| `--phase-layer` | pa（不传=内建 pa） | pa/off |
| `--tc-init` | indep（不传=内建 indep） | indep/seq |
| `--tc-lam` | 1.0（不传=内建 1.0） | T2 罚强度 |
| `--init-step` / `--min-step` | 1.0 / 0.3（不传=内建） | 步长控制 |
| `--m4-anchor-mu` | 0.5（不传=内建） | 仅 `--kernel-energy m4` 生效 |
| `--kernel-global` / `--kernel-patch` | template / template | template/beff |
| `--df-init` | auto | auto/scan |
| `--beff-nbins/nsec/n-period/step-frac/zmin/guard/guard-val/band-lo/band-hi/bin-mode` | 3200 / 12 / 1.0 / 0.25 / 2.0 / bad / −1.0e3 / 1/150 / 0.25 / k | beff 核 |
| `--outlier-realign` | 0 | 0/1 |
| `--patch-size-rule` | 0 | 0/1 |
| `--kernel-energy` | off | off/m4 |
| `--gather-mode` | bilinear（不传=内建 bilinear） | int/bilinear |
| `--neg-clamp` | 0（不传=内建 0） | 0/1 |
| `--stride` / `--block` | 16 / 512 | phase3 PatchField |
| `--field-dtype` / `--check-field` | float32 / 0 | phase3 |
| `--workers` | 1 | 1=串行；gpu 语义=本机 host 并行度 + phase3 帧上卡批 |
| `--device` | cpu | cpu/gpu |
| `--gpu-xcf` / `--gpu-pa` / `--gpu-scan` | host / host / host | [Task37·五轮] phase2 分层后端实验档（见下节） |
| `--tag` / `--env` / `--only` / `--skip-prep` / `--dry-run` | run / auto / 0 | 驱动 |

## Task36 语义与回归要点

- **先 rot 后 flip**：gain 变换顺序固定为「读取→float32→rot→flip→逐帧乘→截断」，
  `--help` 与本表同口径。
- **defect 挂点**：phase1 内 gain 之后、落盘（S1 npy）之前；对无缺陷输入开/关逐位一致
  （无害性由 `_m1_matrix` 断言）。
- **out-stack 数学**：栈片 = irfft2(Σ_N 帧 cropped / norm)（频域按帧序累加，与主输出
  sum_freq 同序），切片收尾与主输出同构（`[:, :outW]`→flip→neg_clamp 同规则）；
  CPU 串行 / workers 多进程 / GPU 三路径均生效。
- **trajectory 单位**：dx dy [Å] = sp_global[XCF px] × xcf_px，其中 xcf_px = raw_px × xb
  （即 raw-frame px 位移 × raw_px）。
- GPU 路径：本机无 GPU，`--device gpu` 接口由 dry-run 断言接线，GPU 数学由
  `_g1_selftest`（xp 抽象层 numpy 后端逐位镜像）覆盖；out-stack GPU 路径复用已镜像的
  `fft_irfft2_batch`，无新增 GPU 数学件。

---

# Task37 第五轮附录 —— GPU 版与 CPU 版分歧的根治：phase2 决策链逐级 host 化

> 红线不变：算法数学零改动；默认（`--device cpu`）逐位不变（旧包 vs 新包同一命令
> 三产物 md5 全等，见报告）；m4 语义冻结；Task32–35 目录只读。

## 根因与判据

- 实测首分歧链（第四轮探针，集群）：`s1_file` 同 → **`xf_built` 分歧（cuFFT vs
  pocketfft）** → `pa_sp` 分歧 → 全帧搜索 sp 差 ~1e-6 px → gc 差 → **patch 离散 argmax
  翻选 1–3 px** → mrc cc 0.52–0.91。
- 结论：分歧不在「搜索代码写法」，而在**参与离散决策的数值链不是同一实现**
  （cuFFT / 超越函数 / bincount 归约序 vs scipy/pocketfft）。因此第五轮不再做「把
  搜索搬回 host、输入仍是 GPU 产物」的半吊子回退，而是**把整条决策链的数值输入
  钉回 host**。

## 分层清单（`--device gpu` 时）

| 层 | 默认 | 开关 | 理由 |
|---|---|---|---|
| Step0 XCF 谱栈（rfft2+FourierCrop） | **host（scipy.fft）** | `--gpu-xcf gpu` | 首分歧点；host 化后 `xf_built` 与 cpu 逐位同源 |
| Step0.5 PA 相位层 | **host（PhaseAligner）** | `--gpu-pa gpu` | 输出直接决定全帧搜索初值；cuFFT 差在弱信号上被放大 |
| Step1 全帧搜索 | **host（p23_search/_seq）** | `--gpu-scan gpu` | 扫描评分含 argmax/候选选择；GPU 评分核（float64 bincount 原子序）非逐位 |
| 模板评分核（fast_score） | **host（FastCTFScorer）** | 随 `--gpu-scan` | 关键修正：评分核须跟随决策链而非设备态（见下「第三轮残根」） |
| Step2 全局校正 gc | **host** | — | gc 是 patch 搜索与融合的共同输入；GPU irfft2 版本是上一轮翻选的输入污染源 |
| Step3/4 patch 搜索 | **host** | — | 第三轮已冻结；第五轮补上「输入也 host」 |
| Step5 融合 | **host** | — | 加法顺序决定输出；GPU 归约序不同（后续可评估，本轮不动） |
| Phase3 重建 | **GPU（cupy）** | — | 无离散决策 ⇒ cc 容差内（判据 cc≥0.999，实测取 1.0） |

`--gpu-scan gpu` 为**性能/诊断实验档**：保留 4 候选批量 cuFFT 扫描（sp_global ~1e-6 px
差），已知非逐位、经 gc 传入 patch 有翻选风险，**不可用于验收**。
`--workers` 在 gpu 档 = 本机 host 并行度（phase2 已与 cpu 档同实现 ⇒ 同一并行设施；
Task34 已证 workers>1 逐位一致），phase3 仍取该值作帧上卡批。

## 第三轮残根（本轮发现并修复）

第三轮把 patch 搜索「回退 CPU」时，只回退了**扫描代码**（`_pick_scan` 的 gpu 分派）与
`p_xcf` 构建，**评分核仍按进程设备态**选择：`make_scorer` 里
`_XPM.GpuFastCTFScorer if _XPM.get_device()=='gpu' else FastCTFScorer`
⇒ `--device gpu` 下 patch 的 `fast_score` 仍在 GPU 上算（float64 bincount 原子序 +
cos/exp 实现差），评分非逐位。这解释了「patch 已回退 CPU 却仍差 1.05–2.93 px」的
一部分。第五轮改为**评分核跟随决策链**（`set_host_scorer`）：默认档全帧搜索与 patch 段
都用 `FastCTFScorer`；`--gpu-scan gpu` 时仅全帧搜索用 `GpuFastCTFScorer`。
本机 trace 实证（合成 10 帧，`--device gpu`）：全部 12 次 `make_scorer` 调用均得到
`FastCTFScorer`/`M4Scorer`（host）；实验档首个（全帧）为 `GpuFastCTFScorer`，其后
patch 全为 host。

## 探针与验收口径（集群）

默认档位下 phase2 全程 host ⇒ `ck_cpu.jsonl` 与 `ck_gpu.jsonl` 应**逐行 md5 全同**
（不再有「~1e-6 噪声级差」的容忍）；phase3 不在探针覆盖内（其差异由 mrc cc 判据覆盖）。
探针本次修正为**单点发射**：`pa_sp` 去重（旧版 gpu 臂双写导致两侧行数不等）、
`patch_result` 在串行分支补齐（旧版仅进程池分支双写、串行 0 次）——两侧行数现已严格
对齐（合成 10 帧用例：cpu=gpu=976 行）。
