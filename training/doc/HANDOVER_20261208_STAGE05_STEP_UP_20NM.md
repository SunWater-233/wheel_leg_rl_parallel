# V0.2 Stage 05（20 N·m 固件合规单阶上台阶）训练与部署交接文档

2026-12-08 · 仓库 `E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel` · 分支 `feature/rma`  
配套设计评审文档：[TRAINING_PLAN_20261207_STAGE05_STEP_UP_20NM.md](TRAINING_PLAN_20261207_STAGE05_STEP_UP_20NM.md) · 前置交接：[HANDOVER_20261207_MODEL49_STEP_UP.md](HANDOVER_20261207_MODEL49_STEP_UP.md)

---

## 1. 交接结论与当前状态

本阶段目标（从冻结实机基线 `model_49.pt` 出发，**不修改 MCU 固件与 USB 协议**、严格遵守 2027 实机 `20 N·m` 腿力矩与 VMC 红线、以现有遥控器 `SC` 抬高腿长 `height_set >= 0.28 m` 直接作为上台阶模式入口、覆盖华南虎/复旦开源 `100–220 mm` 台阶高度、且对 `model_49` 常态控制保持零回归）**已完成仿真训练、全量配对验收、Host 双策略路由实现与部署包导出，当前具备直接上实机分级 A/B 验证条件。**

| 交付项 | 当前状态 | 关键指标 |
|---|---|---|
| 冻结常态基线 `model_49.pt` | ✅ 完整冻结、零改动 | SHA-256 校验一致；实机 7,025 帧离线回放 `0.000e+00` 比特级零误差 |
| 上台阶优胜权重 `stage05b/model_225.pt` | ✅ 训练完成并验收 | 20 N·m + 实机时延 + μ=0.02 立面，在 `h=0.32 m` 下 `100–220 mm` 爬升 **`122/125 (97.6%)`**，`200 mm` 达 **`25/25 (100%)`** |
| 2 ms 固件安全红线合规 | ✅ 100% 通过（`h=0.32 m`） | `175/175` 全过，最差 `max\|theta\| = 61.6°`（MCU 断力线 `90°`）、`min(leg_height_vmc) = 9.84 cm`（MCU 断力线 `0 cm`） |
| 低速不可爬安全退出 | ✅ 通过 | `0.10 / 0.20 m/s` 安全退出率 `50/50 (100%)`（全 350 组 `99/100 = 99.0%`） |
| Host 双策略路由 `DualPolicyController` | ✅ 已实现并闭环验证 | 实机 SC 翻转入口 + 2027 VMC 双轮真实支持力门控（`Fn >= 45 N`）；Genesis 5/5 全高度端到端切换成功、0 误切、切回 `Δq_ref = 0.017 rad` |
| 部署包导出与精度校核 | ✅ 已导出 | `v02_stage05_step_up_20nm_model_225`，Torch vs NumPy 最大误差 **`1.91e-06`** |
| 自动化回归测试 | ✅ 全绿 | 训练端 `92/92` `unittest` 全过；Host 端 `test_host_loop.py` 全部闭环与 SC 序列测试全过 |
| 下一步动作 | ⏳ 待上实机 | 按第 8 节顺序执行：悬空架测试 → 平地零回归 → `100 / 150 / 180 / 200 mm` 分级实机 A/B |

---

## 2. 交付产物与校验清单

> **注意**：`training/outputs/`、`deploy/host/bundles/`、`deploy/host/logs/` 均被 Git 忽略。若迁移到其他工控机/开发机，必须一并拷贝以下未入库产物并核验 SHA-256。

| 类别 | 路径 | SHA-256 / 说明 |
|---|---|---|
| **冻结常态权重** | `training/outputs/rma_support_recovery_20261204_diff_polish/model_49.pt` | `4EB6AC6B6F05E6B419EA66F2C972ADD3D380AB29103E650D621213046C354E0E` |
| **冻结常态部署包** | `deploy/host/bundles/v02_rma_scratch_support_diff_polish_model_49/` | 保持原样未修改 |
| **Stage 05 优胜权重** | `training/outputs/stage05b_step_up_20nm_full_20261208/model_225.pt` | `F053EFC0B762A7BBE3954747F6348561F13BBED9EF7A8586DCB3534C17F75ED6` |
| **Stage 05 部署包** | `deploy/host/bundles/v02_stage05_step_up_20nm_model_225/` | `policy.npz`: `3BDF7BCE69D72A3408C571D21FADAABC81161A53CF2DCA3C3A48C16CFEB7C376`；`torch_parity = 1.91e-06` |
| **Stage 05A 过渡权重** | `training/outputs/stage05a_v2_step_up_20nm_20261208/model_149.pt` | 60–180 mm 过渡阶段热启动源（已用于启动 Stage 05B） |
| **350 组配对验收 CSV** | `training/outputs/stage05b_step_up_20nm_full_20261208/eval_paired_model49_vs_model225_20nm.csv` | `model_49` vs `model_225`，含每条 2 ms 红线峰值与分组统计 |
| **训练配置文件** | `training/configs/stage_05a_step_up_20nm_l01.toml`、`training/configs/stage_05_step_up_20nm.toml` | 已纳入 Git 追踪；历史 `stage_01~04` 配置保持 `40 N·m` 未改 |
| **Host 标定配置** | `deploy/host/configs/joint_calibration.json` | `torque_limits_nm.leg` 已对齐 2027 固件为 **`20.0`**（原 `40.0`） |

---

## 3. 2027 真实固件约束与实机日志结论摘要

**真实固件源码位置**：`E:\ProjectGarage\RoboMater\RL\2027_normal_wheel_legged_infantry`（**不要**以仓库内旧 `deploy/wheel_leg_deploy/` 为准）。本轮全程零修改固件，所有约束均由训练解码器、奖励/终止与 Host 路由器严格遵守：

1. **真实腿部力矩上限 `20.0 N·m`**：`chassis/Application/Config/Inc/robot_param.h` 定义 `JOINT_TORQUE_MAX = 20.0f`，`rl_ctrl_chassis_sunwater.c:SunwaterStepPD()` 对腿关节 PD 力矩硬限幅 `±20 N·m`（轮端 `±5 N·m`）。
2. **指令→力矩反馈最优滞后 `14 ms`（`7 × 2 ms`）**：在 `20:46` 500 Hz 日志上扫描滞后证实，`20 N·m` 限幅 + `14 ms` 延迟使全帧力矩 RMS 从 `1.776 N·m`（旧 40 N·m 假设）降至 `0.722 N·m`。
3. **三条固件硬断力红线**：
   - `|pitch| >= 45°` 或 `|roll| >= 45°` → `RL_SUNWATER_FAULT_ATTITUDE` 断力；
   - **任意 2 ms tick 出现 `leg->height = L0 * cos(phi0 - pi/2 + pitch) <= 0`** → `rl_ctrl_chassis_sunwater.c:SunwaterSample()` 报 `RL_SUNWATER_FAULT_MOTOR (0x0004)` 锁零力矩（已证实 `21:02` LQR 日志中 4 次 `0x0004` 均源于此，且前序交接引用的 44/68/113 s 实为平地残留 `stepup_status`）；
   - 本轮通过共享闭链投影 `StepUpDecoderSpec` 对所有目标强制施加 `L0 ∈ [0.148, 0.340] m` 与 `|theta_target| <= 75°`（对应目标 `height >= 0.038 m`），并在仿真 2 ms 子步监控 `max|theta| <= 80°` 与 `min(leg_height_vmc) > 0.03 m`。
4. **遥控器 `SC` 为边沿翻转开关**：`gimbal/Application/Tasks/Src/remote_task.c:213-215` 中 `SC: down → mid` 翻转 `stepup_flag` 使底盘输出 `height_set = 0.32 m`，且 RL 模式（`SA=UP`）下 LQR 不会自动清零——上阶后 `height_set` 会保持 `0.32 m` 直到操作手再次拨动 `SC: down → mid`（切回 `0.20 m`）。
5. **实机 VMC 支持力标定**：精确复现 2027 `simplify_spring.c:GetCompensation()` 与 `leg_kinematics.c:Leg_GroundDetect()` 后，实测日志 `Fn_L / Fn_R`：
   - 平地/站立：`ember_log_12_6` 中位 `73.2 / 75.0 N`（`p05 = 59.7 N`）；`20:37` 中位 `69.6 / 70.2 N`（`p05 = 57.8 N`）；`20:46` 静止站立 `90.4 / 95.8 N`（`p05 = 65.1 N`）；
   - `20:46` 单轮悬空/不对称卡阶：`min(Fn)` 中位 **`-33.0 N`**（`p10 = -52.9 N`）。
   - 两者存在近 **100 N 清晰间隔**，Host 退出门控设为双轮 `Fn >= 45.0 N` 持续 `0.20 s`，彻底杜绝单轮悬空误切。

---

## 4. 代码改动清单

### 4.1 共享解码与 VMC 模块
- **[training/step_up_decoder.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/step_up_decoder.py)**（新增）：纯 NumPy 可导入、同时提供向量化 PyTorch 版本，统一用于训练、配对评估、导出与 Host 运行时：
  - `StepUpDecoderSpec`：`leg_action_scale = 0.35`，`hip_offset_bounds = [-0.65, 1.75]`，`hipknee_offset_bounds = [-1.25, 1.25]`，`l0_bounds = [0.148, 0.340]`，`max_target_theta_deg = 75.0`，`max_target_rate_rad_s = 14.0`；
  - `project_unified_leg_targets_np/torch`：基于五连杆等长对称解析式 `phi1 = phi0 + alpha`、`phi4 = phi0 - alpha` 的精确无分支投影，天然满足左右镜像等变性与硬安全边界；
  - `vmc_from_unified_legs_np/torch` 与 `estimate_leg_support_force_np`：1:1 复刻 2027 固件 VMC 与 200 N 气弹簧推力补偿（与 65,269 帧实机日志高度误差 `<= 0.011 mm`）；
  - `invert_step_up_leg_actions_np`：切入上阶分支时将当前实测位姿反演为初始 `last_actions`，消除首帧跳变。

### 4.2 训练环境、任务、评估与测试
- **[training/configs/flat.toml](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/configs/flat.toml)** & **[validators.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/configs/schema/validators.py)**：新增 `[task.locomotion.step_up_decoder]` 与 `stairs_task.step_up_v2` 全部默认关闭键（零影响旧配置与历史快照）。
- **[training/tasks/terrains/stairs_mixed.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/tasks/terrains/stairs_mixed.py)**：当 `stairs_legacy_fraction == 0.0` 时自动扩展 `variants` 与 `difficulties` 长度以支持 4/5 档上阶高度（如 `[0.10, 0.15, 0.18, 0.20, 0.22]`）。
- **[training/tasks/base_env.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/tasks/base_env.py)** & **[locomotion_env.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/tasks/locomotion_env.py)**：
  - 新增 50 Hz 单次解码 + 3 步目标延迟缓存（与 Host USB 传输语义完全一致，避免 10 子步重复限速）；
  - 新增 `eval_group_decoders` 支持异构多模型同批次独立解码配对评测；
  - 新增 2 ms 子步级红线监控（`substep_max_abs_theta_rad`、`substep_min_leg_height_vmc`、`substep_max_abs_pitch_rad`、`substep_max_abs_roll_rad`、`substep_leg_sat_frac`）与 `step_up_v2` 85°/2 cm 硬终止保护。
- **[training/tasks/stairs_task.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/tasks/stairs_task.py)**：新增 `step_up_v2` 五状态机（`0:BOTH_LOWER / 1:LEFT_FIRST_UPPER / 2:RIGHT_FIRST_UPPER / 3:BOTH_UPPER / 4:STALL_EXIT`）、左右均衡单轮先上终局出生、SC 晚抬腿/中途取消/上台后降腿语义、落后轮优先进度奖励、支撑侧抗过伸与抗横滚惩罚、下层机会成本防安全港、越唇深度收腿与俯仰接住奖励、2 ms 红线软墙与 20 N·m 持续饱和惩罚。
- **[training/tasks/rewards/scut_rough.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/tasks/rewards/scut_rough.py)**：当 `step_up_decoder.enabled` 时按真实分关节行程计算 `leg_action_overflow`。
- **[training/tasks/metrics.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/tasks/metrics.py)**：每轮训练实时记录 `StepUp/climb_rate`、`ever_upper_rate`、`max_x_m`、`partial_climb_rate`。
- **[training/eval/step_up.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/eval/step_up.py)**：默认 `20.0 N·m`（支持 `--leg-torque-limit`）、按各 checkpoint 各自契约独立解码、姿态终止对齐 2027 固件 `44°`、输出完整 2 ms 红线峰值与 `both_sync / left_first / right_first / lower_stuck` 分组统计。
- **[training/tests/test_stage05_step_up.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/tests/test_stage05_step_up.py)**（新增）：覆盖 Torch/NumPy 解码一致性（`<1e-6`）、硬安全边界、镜像等变性、动作反演、支持力计算与 5 高度赛道布局。

### 4.3 Host 导出与双策略部署
- **[deploy/host/configs/joint_calibration.json](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/deploy/host/configs/joint_calibration.json)**：`torque_limits_nm.leg: 40.0 → 20.0`。
- **[deploy/host/export_policy.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/deploy/host/export_policy.py)**：将 `step_up_decoder` 写入 `policy_meta.json["contract"]`。
- **[deploy/host/policy_runtime.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/deploy/host/policy_runtime.py)**：
  - `PolicyBundle` / `WheelLegPolicyController` 支持 `step_up_decoder` 闭链解码（旧 bundle 走原路径比特不变）；
  - 新增 `DualPolicyController`：状态机 `NORMAL ↔ STEP_UP → EXIT_TRANSITION → NORMAL`，严格实现评审 §9.1–§9.2（至少 2 帧不同新鲜 `obs.seq` 且 `rl_flags==1 && fault_flags==0` 后才检测 `height_set >= 0.28 m`；故障/失控立即清回 `NORMAL`；退出需 `height_set <= 0.24 m` 且连续 `0.20 s` 满足双轮 `Fn >= 45 N` + 轮速一致 + `|h_L - h_R| <= 3.5 cm` + `|pitch| <= 10°, |roll| <= 8°, |wx|,|wy| <= 1.0` + 关节位于 `model_49` `±0.25 rad` 包络内，切回叠加 3 帧 60 ms 线性平滑融合）。
- **[deploy/host/rl_host_runner.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/deploy/host/rl_host_runner.py)**：新增可选参数 `--step-up-bundle <dir>`（不传则与原版完全一致；传入则自动启用 `DualPolicyController` 并在 1 Hz 状态行打印 `pol=NORMAL/STEP_UP/EXIT_TRANSITION`）。
- **[deploy/host/tests/test_host_loop.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/deploy/host/tests/test_host_loop.py)**：新增 `test_dual_policy_sc_toggle_and_load_gate`，验证全部 5 类 SC 序列、单轮悬空误切拦截与常态 0 误差一致。

---

## 5. 训练历程与关键排雷记录

在 RTX 4060 Laptop（8 GB VRAM，2048 并行环境，~10.5–11.4 s/iter）上共执行 3 次训练迭代，过程与根因如下：

| 阶段 / 输出目录 | 课程与改动 | 结果与诊断 |
|---|---|---|
| **Stage 05A v1**<br>`stage05a_step_up_20nm_l01_20261207` (150 iters) | `100/150/180 mm`，`fall_weight=200` | **安全港陷阱**：`climb=0/45, fell=0, max_x≈-0.35 m`。下层静止可白赚 `+5.3/s` 直立/高度分（`+34.5/ep`），冲阶摔倒一次扣 `-200`，策略学会在台阶前刹车避险。 |
| **Stage 05A v2**<br>`stage05a_v2_step_up_20nm_20261208` (150 iters) | 加入下层 `-5.5/s` 机会成本、`fall_weight=25`、入口含 `60 mm`（`60/100/140/180 mm`） | **打破安全港**：双轮成功抬高越过所有台阶（220 mm 实测 `max_wheel_z=267 mm`，`roll<1.1°`），但后摆引导叠加撞墙力矩导致越唇瞬间前倾达 `43°–45°`，被截断于 `x≈+0.15 m`。 |
| **Stage 05B（最终）**<br>`stage05b_step_up_20nm_full_20261208` (250 iters，热启动自 05A v2 `model_149`) | 全五档 `100/150/180/200/220 mm`，去掉后摆诱导、强化深度收腿（`L0→15.5 cm`）+ 越唇俯仰接住奖励 + 提前俯仰软墙（`25°/32°`） | **`model_225.pt` 达成全面达标**：75 组配对 `44/45 (97.8%)`、`low_safe=30/30`、`redline=75/75`；350 组压力评测 `h=0.32 m` 下 `122/125 (97.6%)`、`redline=175/175 (100%)`。 |

> **为什么选 `model_225.pt` 而不是末轮 `model_249.pt`？**  
> `stage05b` 评测显示 `model_200`（`44/45`，但 `low_safe=0/30`）→ **`model_225`（`44/45` 且 `low_safe=30/30`、`redline=75/75`、`left_first=2/2`、`right_first=3/3`）** 为帕累托最优点；iter 225 之后由于 `adaptive` LR 在高回报下波动（`rma_backbone_lr` 升至 `0.0019`），`model_249` 出现策略漂移退化（回落至 `12/45`）。后续若继续精修，建议直接从 `model_225.pt` 低学习率（`3e-5`、`max_action_std=0.25`）微调。

---

## 6. 量化验收汇总

### 6.1 350 组大偏角/全速域压力配对评测（`eval_paired_model49_vs_model225_20nm.csv`）
工况：`step_heights = [100, 150, 180, 200, 220] mm` × `speeds = [0.10, 0.20, 0.80, 1.00, 1.20, 1.50, 1.80] m/s` × `heights = [0.28, 0.32] m` × `skews = [-0.22, -0.14, 0.0, +0.14, +0.22] rad`（最大 `±12.6°` 偏角），`20 N·m` + `--hw-timing` + `--split-base`。

| 模型 / 子集 | 100 mm | 150 mm | 180 mm | 200 mm | 220 mm | 总爬升率 | 低速安全退出 | 2 ms 红线通过 |
|---|---|---|---|---|---|---|---|---|
| `model_49.pt`（全部 350 组） | 1/50 | 0/50 | 0/50 | 0/50 | 0/50 | 1/250 (0.4%) | 52/100 (52.0%) | 241/350 (68.9%) |
| **`model_225.pt`（`h=0.32 m`，实机 SC 档，175 组）** | **24/25** | **25/25** | **25/25** | **25/25** | **23/25** | **122/125 (97.6%)** | **50/50 (100.0%)** | **175/175 (100.0%)** |
| `model_225.pt`（`h=0.28 m`，下限边界，175 组） | 25/25 | 15/25 | 22/25 | 25/25 | 23/25 | 110/125 (88.0%) | 49/50 (98.0%) | 171/175 (97.7%) |
| **`model_225.pt`（全部 350 组汇总）** | **49/50** | **40/50** | **47/50** | **50/50** | **46/50** | **232/250 (92.8%)** | **99/100 (99.0%)** | **346/350 (98.9%)** |

- 关键动力学统计（`model_225` 全部 350 组）：中位爬升耗时 `2.76 s`，P95 2 ms `|pitch| = 33.7°`，P95 2 ms `|roll| = 5.5°`，全局最差 2 ms `max|theta| = 61.6°`，最差 2 ms `min(leg_height_vmc) = 9.84 cm`，中位单侧饱和时长 `0.160 s`。

### 6.2 Host 双策略端到端闭环与常态零回归验证
- **实机正常日志零回归**：
  - `ember_log_12_6`（`h<=0.24 m`，3,046 帧）：`non_normal = 0`，`max_act_diff = max_q_diff = max_v_diff = max_tau_diff = 0.000e+00`；
  - `20261207_203723_m49_test_unified`（`h<=0.24 m`，3,979 帧）：`non_normal = 0`，`max_act_diff = max_q_diff = max_v_diff = max_tau_diff = 0.000e+00`。
- **Genesis 真实双策略闭环（`NORMAL → SC ON → STEP_UP 爬阶 → 台面稳住 → SC OFF → EXIT_TRANSITION → NORMAL`）**：
  - `100 / 150 / 180 / 200 / 220 mm` **5/5 全部成功爬阶、全部成功切回 `NORMAL`、0 摔倒、0 误切**；
  - 切入最大跳变：`Δq_ref = 0.0593 rad`、`Δv_ref = 4.40 rad/s`、`Δτ_PD = 6.51 N·m`；
  - 切回最大跳变：`Δq_ref = 0.0173 rad`、`Δv_ref = 0.56 rad/s`、`Δτ_PD = 2.93 N·m`。

---

## 7. 已知边界、后续优化方向与环境避坑

1. **`h = 0.28 m` + 极大偏角（`±0.22 rad = ±12.6°`）的 4 例失败**：350 组压力评测中全部 4 例超 45° 红线均出现在 `h = 0.28 m, skew = ±0.22 rad`（150 mm 3 例、180 mm 1 例）；在实机 SC 档 `h = 0.32 m` 下全部 `175/175` 无红线违例。实机操作请始终通过 SC 档位在 **`0.32 m`** 站高下入阶。
2. **超大偏角（`±0.22 rad`）单轮先上补爬余量**：在 `±0.14 rad`（±8°）内单侧恢复 `5/5 (100%)`；在 `±0.22 rad`（±12.6°）极端偏角下全 350 组单侧接触组为 `left_first=5/12`、`right_first=7/13`（左右对称性良好，但极端偏角仍有提升空间）。若后续需支持 >12° 斜切上阶，可从 `model_225.pt` 出发、提高 `step_up_partial_spawn_prob = 0.35` 与 `step_up_skew_rad = 0.28` 做小学习率（`3e-5`）精修 80–100 轮。
3. **本机 Windows Python 环境避坑**：本机终端下直接运行 `uv run` 或 `.venv\Scripts\python.exe` 会触发 `_ctypes` `DllMain (0xc06d007e)` 错误；请使用基础 Python 解释器显式挂载 `.venv\Lib\site-packages` 与 Quadrants 缓存路径：
   ```powershell
   $py = "C:\Users\SunWater\AppData\Roaming\uv\python\cpython-3.12.11-windows-x86_64-none\python.exe"
   $env:PYTHONPATH = "E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training;E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training\.venv\Lib\site-packages"
   $env:QD_OFFLINE_CACHE_FILE_PATH = "E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training\.cache\quadrants"
   ```

---

## 8. 实机上车操作手册与分级 A/B 验收清单

### 8.1 启动命令（工控机 / Host）
```powershell
python deploy/host/rl_host_runner.py `
  --port COMx `
  --bundle deploy/host/bundles/v02_rma_scratch_support_diff_polish_model_49 `
  --step-up-bundle deploy/host/bundles/v02_stage05_step_up_20nm_model_225 `
  --calibration deploy/host/configs/joint_calibration.json `
  --tag stage05_m225_ab
```
- 悬空架首测先加 `--gain-scale 0.3`，确认方向、腿高与模式切换无异常后再去掉 `--gain-scale`（恢复 `1.0`）。
- 仅跑旧基线对照组时，去掉 `--step-up-bundle` 参数即可（或保持 `SC` 不拨，两者比特完全等价）。

### 8.2 分级上车检查单（必须逐级通过后再进下一级）
1. **阶段 A · 悬空架验证（`--gain-scale 0.3` → `1.0`）**：
   - `SA=UP`（`height_set=0.20 m`）→ 终端打印 `pol=NORMAL`，电机无抖动、无故障；
   - 拨一次 `SC: down → mid`（`height_set=0.32 m`）→ 切入 `pol=STEP_UP`，四腿平稳伸展，无 `0x0004`；
   - 再拨一次 `SC: down → mid`（`height_set=0.20 m`）→ 切入 `pol=EXIT_TRANSITION` 且因为悬空（`Fn < 45 N`）**保持不切回 `NORMAL`**；
   - 拨 `SA` 退出 RL 或触发保护 → 立即清回 `pol=NORMAL` 并下发零力矩。
2. **阶段 B · 平地零回归与无缝切换**：
   - `SC` 关闭（`0.20 m`）：验证驻车 pitch、起停、急转、小陀螺与 `model_49` 体感完全一致；
   - 平地静止与慢行中拨 `SC: down → mid`（`0.20 → 0.32 m`）再拨回（`0.32 → 0.20 m`）：确认平稳落回 `pol=NORMAL`，无抬头/顿挫；
   - 用 `deploy/host/analyze_deploy_log.py <log_dir>` 核查切入/切回瞬间 `Δq_ref`、`Δτ_PD`、`max|theta|` 与 `min(leg_height)`。
3. **阶段 C · 台阶分级 A/B（`100 mm → 150 mm → 180 mm → 200 mm`）**：
   - 距台阶 `0.8–1.2 m` 前拨 `SC: down → mid` 将腿高拉至 `0.32 m`（进入 `pol=STEP_UP`）；
   - 以 **`0.9–1.4 m/s`** 正向入阶（并按左偏 / 正对 / 右偏各测试 3 次以上），全程同步侧拍录像并保存 500 Hz 日志；
   - 上台稳住约 `0.5 s` 后，再拨一次 `SC: down → mid` 将腿高降至 `0.20 m`，确认平滑切回 `pol=NORMAL (model_49)`；
   - **止损条件**：任意一档若出现 `RL_SUNWATER_FAULT_MOTOR (0x0004)`、`RL_SUNWATER_FAULT_ATTITUDE (0x0008)`、连续 2 次单侧卡阶无法退出、或切回 `NORMAL` 瞬间明显跳变，立即暂停升级高度并调取同目录 `obs_500hz.npz` + `control_50hz.csv` 复盘。
