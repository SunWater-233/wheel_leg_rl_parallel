# V0.2 上台阶训练交接

2026-12-07 · 仓库 `E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel` · 分支 `feature/rma`

## 接手目标

从实机用过的 `v02_rma_scratch_support_diff_polish_model_49` 出发，保留其常态控制，只训练一个新的上阶 policy。上阶 policy 同时控制两腿两轮，正对台阶时学习本车 LQR 的收腿和摆腿轨迹，一侧先上时学习支撑侧稳住、落后侧补爬，双轮承重并回稳后切回旧策略。首轮范围为正向单级台阶和显式上阶请求，既有下阶、提速和其他行为进入回归套件。

现有成果是日志诊断、设计方案和参考源码定位。上阶分支尚未实现，重训尚未启动。12 月 6 日混训报告已记录平地变高退化。12 月 7 日上机的是 BC v3，日志显示驻稳 pitch 也有退化。该权重仿真上阶通过 41/96，其中 0.1 和 0.2 m/s 两档指令为 0/32。 [上一轮报告](TRAINING_REPORT_20261206_WHEEL_LEG_STAIRS_SPEED.md) · [BC v3 上阶结果](training/outputs/plan_20261207_m49_anchor/init_bc_v3/iter0_step_up.csv)

本任务对应 **Stage 05 单级上台阶**，直接从现有 `model_49.pt` 开始。`stage_04_support_polish.toml` 用于复现常态支撑精修。Stage 05 的独立行程、接触阶段和切换逻辑实现后，再注册上阶训练配置。 [训练配置索引](training/configs/README.md)

## 基线和实机证据

- **基线权重**为 `model_49.pt`，SHA-256 为 `4eb6ac6b6f05e6b419ea66f2c972add3d380ab29103e650d621213046c354e0e`。旧腿动作缩放为 `0.20`，物理偏移限幅为 `±0.35 rad`。 [权重](training/outputs/rma_support_recovery_20261204_diff_polish/model_49.pt) · [部署包](deploy/host/bundles/v02_rma_scratch_support_diff_polish_model_49/policy_meta.json) · [训练配置](training/configs/stage_04_support_polish.toml)
- **本批次实测的新权重**为 `v02_20261207_m49_anchor_unified_v3`，对应 `init_bc_v3/model_bc_m49_unified_v3.pt`。它的全局腿动作缩放为 `0.50`、偏移限幅为 `±3.50 rad`。 [新版部署包](deploy/host/bundles/v02_20261207_m49_anchor_unified_v3/policy_meta.json)
- **交接文件位置**。checkpoint、部署包和实机日志均被 Git 忽略。`Ref_Git` 和 `BBS_Website` 位于仓库的同级目录。换机器时需要从这份工作区带上对应文件，仓库克隆只提供受版本控制的记录。

| 日志 | 用途与取段 |
| --- | --- |
| [20:23 unified](deploy/host/logs/20261207_202304_m49_test_unified/events.log) | RL 闭环 15.26 s，无 `STEPUP`。可用于本批次常态观测。 |
| [20:37 unified](deploy/host/logs/20261207_203723_m49_test_unified/control_50hz.csv) | 新版平地对照，RL 闭环 92 s。 |
| [20:46 unified step](deploy/host/logs/20261207_204631_m49_test_unified_step/control_50hz.csv) | RL 上阶尝试，重点看 42、101、118、142 s 一带，逐帧复查用同目录的 [500 Hz 观测](deploy/host/logs/20261207_204631_m49_test_unified_step/obs_500hz.npz)。 |
| [21:02 unified step](deploy/host/logs/20261207_210213_m49_test_unified_step/control_50hz.csv) | Host 为 `dry_run`，RL 闭环 0 s。用下位机 `STEPUP` 段作为 LQR 轨迹参考。 |
| [ember_log_12_6](deploy/host/logs/ember_log_12_6/control_50hz.csv) | SHA 校验一致的旧 `model_49` 实机数据，用于旧版驻稳对照。 |

**上阶动作。** 用固件 VMC 从实测关节角重算机身坐标下的摆角 `φ0 − π/2` 和有效腿长 `L0`。21:02 的 `44.00–44.96`、`68.02–69.12`、`113.70–114.82 s` 三段均无故障并返回 `NORMAL`。有效腿长约从 21 cm 缩到 15 cm，双腿摆到约 −55° 后回摆，左右摆角差最大约 2.3°，roll 峰值低于 0.9°。相对 20 cm 名义姿态，实测 φ1 偏移峰值约 0.8 rad、φ4 约 1.2 rad，这两个值用于估计行程。该文件另有 6 次 `MOTOR_OFFLINE`，从成功示范候选中排除。三段仅凭遥测可确认动作和模式转换，是否跨越及真实接触顺序以同步侧拍补证。LQR 段的 CSV `q_ref` 仍是 Host 旁路策略计算结果，教师轨迹用实测 `q_obs` 或经验证的固件参考。 [固件 VMC](deploy/wheel_leg_deploy/chassis/Application/Tasks/Src/chassis_dynamics.c) · [LQR 事件](deploy/host/logs/20261207_210213_m49_test_unified_step/events.log)

**单侧卡阶。** 操作者现场观察到一只轮能上台阶，另一只留在下方。20:46 的 42.48、101.54、118.56、142.92 s 都出现左 φ4 已回到 +0.3 至 +4.3 N·m、右 φ4 仍在 −19.5 至 −20.7 N·m 的分化。42.30 s 起主机估算 PD 一度触到 −40 N·m，42.60 s 左右有效腿长约 20.5 和 27.3 cm，roll 达 16.4°，退出前约 30.5°。这组日志支持左右响应分化，具体哪只轮在上沿由侧拍确认。镜像入阶后若仍固定同一侧卡住，对照该侧净空、零位和力矩响应。 [RL 事件](deploy/host/logs/20261207_204631_m49_test_unified_step/events.log)

**Pitch 回归。** 旧版与 20:37 新版按约 20 cm 指令站高、近零速度指令保持至少 0.5 s、轮速折算小于 0.12 m/s 筛选已接管驻稳样本。旧版和新版分别取到 20.06 s 和 35.88 s，`|pitch|` P95 为 0.23° 和 0.66°，pitch 标准差为 0.10° 和 0.22°。两版名义 PD 相同，新版驻稳腿偏移低于旧限幅。用同一份 20:37 遥测离线回放，两版腿关节目标差 RMS 为 0.061 rad，共模轮速目标差折算 RMS 为 0.36 m/s。这支持优先保护原策略的腿轮配合。闭环归因用同车、同站高和地面的配对实机复验。

## 方案与接口

1. **两条控制路径，只训练一个 policy。** 原 `model_49` 的 actor、RMA、驻车、指令调理和动作解码原样运行。新增 policy 只在显式上阶流程中启用，负责同步摆腿和单侧补爬。首个原型由 Host 接收上阶请求，底盘保持 `NORMAL`。当前 USB 上行没有独立上阶请求位，固件正式 `STEPUP` 摆腿阶段会收回 RL 控制权。
2. **分支专用行程。** 在上阶阶段采用分阶段的 LQR 目标加有界的 RL 修正量，输出仍走关节目标角与轮速目标接口。用实际闭链几何检查干涉、净空和可跟踪速度，再定按关节、按阶段的目标角与变化率限幅。常态仍用 `±0.35 rad`。训练、评测、导出和部署使用同一套上阶解码。保留底层力矩与姿态保护，用实测响应建模高负载下的力矩差距。
3. **逐轮接触阶段。** 区分双轮在下层、左先上、右先上、双轮上层、卡阶退出。一侧上沿承重后，保持该侧支撑并限制继续顶推，落后侧独立收腿、获得净空和摆过边缘。持续无进展时卸载并进入稳住或受控退回。进度奖励在第一只轮上沿后切到落后轮，覆盖越沿位置、轮底净空和承重，避免平均轮高或最高轮继续上升时掩盖另一侧卡住。
4. **接管和退出。** 进入时从当前实测状态生成首个参考目标，各策略的观测历史与 `last_actions` 按其各自归一化口径初始化。训练从同样的切入状态开始。双轮上沿持续承重并回稳后，先把输出过渡到旧策略可接管的姿态，再交回常态。取消、超时和单侧挂阶也要覆盖；固件安全仲裁持续生效。
5. **仿真与部署信号。** 左右轮的真实接触力、轮子相对边缘位置和地形高差用于仿真标签、教师和奖励。实机分支输入可从已有 IMU、关节、左右轮速和电机反馈力矩中选取，用同步侧拍校验接触推断。首轮从明确请求开始，自动前探和误触发率另行验证。

[Host 运行时](deploy/host/policy_runtime.py) · [USB 上行协议](deploy/wheel_leg_deploy/chassis/Application/Communication/Inc/rl_comm.h) · [固件接管](deploy/wheel_leg_deploy/chassis/Application/Tasks/Src/chassis_task.c) · [现有上阶训练任务](training/tasks/stairs_task.py)

## Stage 05 实施顺序

| 步骤 | 工作与验收点 |
| --- | --- |
| 0. 复现基线 | 核验 checkpoint 和部署包 SHA，固定工况、种子、标定和时延。用同一录包跑新旧 Host 路径。上阶关闭时逐帧比较关节目标、轮速和 PD 指令，要求一致。 |
| 1. 对齐教师和仿真 | 按接近、收腿、摆腿、落轮承重、伸腿回稳切分 LQR 轨迹。确认摆角符号、零位和实物台阶高度、边缘、台面深度。用同轨迹回放校对腿长、相位、响应滞后及负载。组织正常上阶和左右先接触示范，完整回合从台阶下起步。 |
| 2. 模仿与闭环微调 | 从旧 `model_49` 初始化上阶策略。先模仿 LQR 的阶段参考，再在策略自己的 rollout 上用教师纠偏并做 PPO。保留 50 Hz 策略与 500 Hz PD、动作及反馈延迟、轮端齿隙。用阶段奖励覆盖提前收腿、落后轮越沿、双轮承重、roll 与顶推损失。 |
| 3. 扩课 | 先学低一级、正对、LQR 已验证的实际入阶速度，再逐步扩大高度、速度、起步距离和镜像小偏角。各档混入单侧低摩擦、早晚触发、收杆和只上一轮的样本。困难档达标后继续采旧档。正式评测关闭 `allow_body_slide`，从台阶下完整接近。 |
| 4. 回归和上车 | 固定留出种子做仿真配对，验证训练权重与部署输出一致。通过后做同车实机 A/B，记录视频、500 Hz 遥测和实际接管标志。保存上阶成功、单侧补爬、退出和切回后的典型失败轨迹。 |

现有上阶评测使用新的默认工况。以下命令在 `training/` 下运行，按左偏、正对、右偏跑一轮旧策略基线。台阶高度参数按现场尺寸调整。 [step_up 评测](training/eval/step_up.py) · [默认评测工况](training/eval/profiles/flat_motion.toml) · [部署导出](deploy/host/README.md)

```powershell
$base = "outputs/rma_support_recovery_20261204_diff_polish/model_49.pt"
uv run --locked python -m eval.step_up $base --hw-timing --split-base --step-heights 0.10 --skews=-0.14,0,0.14 --output outputs/repro_model49_baseline/step_up.csv
```

扩展评测时把左先上、右先上、双轮在下层卡住分组，加入实际承重时间差和单侧饱和持续时间。现有训练任务的收腿奖励主要取平均值，卡阶检测使用较高一侧的轮高增量，优先补上落后轮的判据。 [上阶训练任务](training/tasks/stairs_task.py)

## 验收与交付

- **上阶**按实测台阶高度和实际入阶速度分别报告。首轮留出仿真建议可爬档成功率 ≥90%，不可爬档安全退出率 ≥95%。成功要求双轮上层承重、车身清边并回稳 0.5 s。逐组记录触阶前收腿量、落后轮补爬成功率、两轮承重时间差、峰值 roll、碰板和高负荷跟踪误差。实车用同角度、反方向的入阶测试核对左右对称性。
- **常态**逐项复验驻车 pitch P95 与角速度、转向、平地起停与变高、正倒车下阶、横滚冲击、起身和复杂地形。把误触发、取消、单侧挂阶退出和爬完切回单列。对同一基线和相同场景比较，出现可重复退化的 checkpoint 淘汰。原分支关闭上阶时仍须通过逐帧输出一致性检查。 [旧版回归口径](HANDOVER_20261204_SUPPORT_DIFF_POLISH.md)
- **交付**包括上阶专用配置和 checkpoint、常态与上阶的部署选择和动作契约、可复现种子及工况、上阶与常态分开的配对 CSV、实机对照片段。计划先验证一个上阶 policy 的可行性，后续统一权重或自动触发单独评估。

## 华南虎与复旦的参考位置

| 参考 | 本轮采用方式 |
| --- | --- |
| [华南虎文章 §4.2–4.3](<../BBS_Website/华南理工大学/【RM2026 华南理工大学 华南虎战队】轮足步兵强化学习运动控制训练与部署框架开源-RoboMaster 社区.html>) | 同轨迹真机与仿真回放，检查闭链响应和高负荷力矩；参考轨迹奖励先宽后紧，用本车 LQR 定动作时序。 |
| [华南虎 stair.py](../Ref_Git/wheeled-legged_RL/source/agent_tasks/agent_tasks/direct/wheelbipe/state_machines/stair.py) · [预训练配置](../Ref_Git/wheeled-legged_RL/pretrained/26_infantry/rough_rotation_stair/2026-07-30_09-16-27/params/env.yaml) | 逐轮前探、接触、成功与超时事件可作仿真参考。附带的三套 `rough_rotation_stair` 配置均关闭前探和该状态机。逐轮高度奖励在参考代码里最后取平均，本轮改为在单侧上沿后关注落后轮。 |
| [复旦部署](../Ref_Git/XYEGA_RM2026_WheelLeg_Infatry_RLdeploy/readme.md) · [实车 chassis.cpp](../Ref_Git/XYEGA_RM2026_WheelLeg_Infatry_RLdeploy/source_code/User/Application/chassis/chassis.cpp) | 借鉴独立策略入口、每策略参数及切换时重建观测历史和上一动作状态。 |
| [复旦训练地形](../Ref_Git/fudan_rl_wheel_leg/plane/wheel_legged_gym/utils/terrain.py) · [课程更新](../Ref_Git/fudan_rl_wheel_leg/plane/wheel_legged_gym/envs/base/legged_robot.py) | 借鉴难度逐级变化和升降档重采样。晋级以双轮上沿成功和左右镜像工况分别达标为依据。 |
