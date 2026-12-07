# 训练配置索引与 Stage

**当前任务从实机基线 `model_49` 起步。** 先复现旧策略，再从它派生上阶策略。小陀螺同样从这条常态基线评估，达到目标就沿用，存在差距时再微调。主动跳跃建立独立的起跳、腾空、落地任务。换整车结构、动作接口或主要观测后，再考虑重跑基础 Teacher 和 Student。

## 日常入口和训练顺序

| Stage | 起点 | 入口与完成条件 |
| --- | --- | --- |
| **00 复现常态基线** | 已部署的 [model_49.pt](../outputs/rma_support_recovery_20261204_diff_polish/model_49.pt) | 先复跑驻车、起停、变高、转向、复杂地形和下台阶制动。保存基线 CSV 和实机录包。 |
| **01 平地 Teacher** | 随机权重 | [平地配置](stage_01_teacher_flat.toml)。只在重建基础策略时运行。先验收前后移动、起停、变高和原地转向。 |
| **02 地形 Teacher** | Stage 01 通过的权重 | [地形配置](stage_02_teacher_terrain.toml)。扩大地形、摩擦、推扰和落地制动工况，配对检查平地和粗糙地形。 |
| **03 RMA Student** | Stage 02 通过的 Teacher | [Student 配置](stage_03_rma_student.toml)。固定原策略，用可部署的本体观测和动作历史训练估计器，复验基本运动和域随机化工况。 |
| **04 常态支撑精修** | 已归档的差动蒸馏权重 [sym80_diff25.pt](../outputs/rma_support_recovery_20261204_diff_distill/sym80_diff25.pt) | [精修配置](stage_04_support_polish.toml)。用旧版记录复现最后一段，检查驻稳 pitch、横滚抗扰和其他常态指标。实机基线仍以已核验的 `model_49` 为锚点。 |
| **05 单级上台阶** | Stage 00 的 `model_49` | 新分支待实现。用本车 LQR 示范初始化上阶动作，关节行程按上阶阶段单独限制。验收正对、左先上、右先上、卡阶退出和切回；常态路径做逐帧等价回放。 [上阶交接](../../HANDOVER_20261207_MODEL49_STEP_UP.md) |
| **06 小陀螺** | Stage 00 的 `model_49` | 先扫高转速左右旋转、带平移和收杆减速，记录 yaw 跟踪、pitch/roll 和驱动限幅，再决定是否需要高转速专用微调。 |
| **07 主动跳跃** | 已验证的常态站稳和落地恢复能力 | 先校准闭链机构的动态行程、力矩响应和落地接触。建立显式起跳、空中姿态、落地承重和回稳评测，再训练单独的跳跃 policy。 |

00、05、06 和 07 是使用与能力阶段。01–04 是基础模型的训练阶段。05–07 各自从已验收的常态基线派生。

## 从现有权重直接复现

以下命令在 `training/` 执行。首次建环境运行 `uv sync --locked`。checkpoint 同目录保留 `run_config.json`，然后先跑少量固定工况得到基线结果。

Windows 上如果默认的 Quadrants 缓存目录不可写，在当前 PowerShell 会话指定项目缓存目录后重试。

```powershell
$env:QD_OFFLINE_CACHE_FILE_PATH = Join-Path $PWD.Path '.cache\quadrants'
```

```powershell
$base = "outputs/rma_support_recovery_20261204_diff_polish/model_49.pt"
$out = "outputs/repro_model49_baseline"
Get-FileHash -Algorithm SHA256 -LiteralPath $base
uv run --locked python -m eval.parking_stability $base --timing-profile upper --output "$out/parking_upper.csv"
uv run --locked python -m eval.flat_height $base --output "$out/flat_height.csv"
uv run --locked python -m eval.yaw_stability $base --timing-profile hw20ms --output "$out/yaw_low.csv"
uv run --locked python -m eval.step_up $base --hw-timing --split-base --step-heights 0.10,0.15,0.20,0.22 --skews=-0.14,0,0.14 --output "$out/step_up.csv"
```

基线 SHA-256 为 `4eb6ac6b6f05e6b419ea66f2c972add3d380ab29103e650d621213046c354e0e`。上阶命令刻意复用现有评测，供后续候选按实际台阶尺寸做配对比较。当前 `step_up` 结果能区分登台和安全退出，单侧先上及另一侧补爬仍要扩展评测。完整基线还包括 [行驶速度](../eval/flat_speed.py)、[腿部冲击](../eval/leg_impact.py)、[下阶制动](../eval/landing_brake.py) 和 [复杂地形](../eval/complex_terrain.py)。 [上阶评测](../eval/step_up.py) · [旧版验收结果](../../HANDOVER_20261204_SUPPORT_DIFF_POLISH.md)

**小陀螺先评测。** `model_49` 的训练快照已有近零纵向速度下的 `|wz|=4.5–7` 和 `7–10 rad/s` 两组指令。`eval.yaw_stability` 只验原地转向 `±1.2/2.0/2.8 rad/s`。先在目标遥控档补齐左右高转速、旋转中平移、松杆退出的测试，再用候选和 `model_49` 做配对。需要微调时复用已有指令采样、偏航跟踪和扰动配置，从旧权重用新优化器启动独立运行。 [常态支撑精修配置](stage_04_support_polish.toml) · [现有偏航评测](../eval/yaw_stability.py)

**跳跃复用的是落地和常态能力。** 仓库里已有带速腾空落地、下阶制动和低姿恢复，可作为落地侧的回归与初始化参考。主动起跳需要独立的阶段信号、足够的可达行程和驱动响应，以及空中姿态与落地后回稳指标。当前固件在 `jump_state != NO_JUMP` 时会收回 Host RL 控制，应在训练立项时一起设计接管路径。 [仿真落地复位](../tasks/locomotion_env.py#L608) · [固件接管条件](../../deploy/wheel_leg_deploy/chassis/Application/Tasks/Src/chassis_task.c#L51)

## 需要重训基础策略时

以下配置经实际 loader 验证，与对应的历史保存快照展开后逐项相同。用 `--init-checkpoint` 开新阶段并创建新优化器，用 `--resume` 续同一训练回合并恢复优化器。比对历史产物时，以历史快照中的机器人模型、种子、后端和并行规模为准。产生新结果时使用新的输出目录。

| 入口 | 历史训练规模 | 输入与复现边界 |
| --- | --- | --- |
| 01 平地 Teacher | 4096 环境 × 800 轮，seed 42 | 随机权重，对应 [teacher_flat_v2 快照](../outputs/rma_scratch_local_20261202/teacher_flat_v2/run_config.json)。 |
| 02 地形 Teacher | 4096 环境 × 800 轮，seed 42 | 从 `teacher_flat_v2/model_799.pt` 开始，对应 [teacher_terrain 快照](../outputs/rma_scratch_local_20261202/teacher_terrain/run_config.json)。 |
| 03 RMA Student | 4096 环境 × 200 轮，seed 2131 | 生产沿袭使用 [stage2m_robust_4096/model_180.pt](../outputs/rma_scratch_local_20261202/stage2m_robust_4096/model_180.pt)。从自己新跑的 Stage 02 进入 03 也是可用的新实验，产物对应新的谱系。 [Student 快照](../outputs/rma_scratch_local_20261202/student_from_2m180/run_config.json) |
| 04 常态支撑精修 | 7168 环境 × 50 轮，seed 775 | 以 `sym80_diff25.pt` 为固定输入，对应 [diff_polish 快照](../outputs/rma_support_recovery_20261204_diff_polish/run_config.json)。调小并行数可冒烟，正式复现采用快照中的规模。 |

```powershell
$run = "outputs/repro_foundation"
$teacher = "outputs/rma_scratch_local_20261202/stage2m_robust_4096/model_180.pt"
$distilled = "outputs/rma_support_recovery_20261204_diff_distill/sym80_diff25.pt"
uv run --locked main.py train --config configs/stage_01_teacher_flat.toml --backend cuda --seed 42 --num-envs 4096 --iterations 800 --output "$run/teacher_flat"
uv run --locked main.py train --config configs/stage_02_teacher_terrain.toml --backend cuda --seed 42 --num-envs 4096 --iterations 800 --output "$run/teacher_terrain" --init-checkpoint "$run/teacher_flat/model_799.pt"
uv run --locked main.py train --config configs/stage_03_rma_student.toml --backend cuda --seed 2131 --num-envs 4096 --iterations 200 --output "$run/student_from_2m180" --init-checkpoint $teacher
uv run --locked main.py train --config configs/stage_04_support_polish.toml --backend cuda --seed 775 --num-envs 7168 --iterations 50 --output "$run/support_polish" --init-checkpoint $distilled
```

Stage 02 到旧 Student 之间还有地形强化与模仿。旧 Student 到 `sym80_diff25.pt` 之间还有联合微调、抗扰、驻车和差动蒸馏。上面的命令以两个保存的中间权重为起点，复现关键训练段。回溯完整旧谱系时，从各运行的 `run_config.json` 的 `run.init_checkpoint` 查直接父项，蒸馏等非 PPO 工具以原运行记录为准。训练产物和实机日志被 Git 忽略。迁移时连同权重、相邻快照、运行命令、仓库提交号和资产 SHA 一起移交。复跑同一配方的产物以配对评测核验。 [旧地形和 Student 谱系](../../deploy/host/doc/rma_scratch_handover_20261203.md) · [支撑精修谱系](../../HANDOVER_20261204_SUPPORT_DIFF_POLISH.md)

## 配置放置方式

- 训练管理器显示本目录的 4 个 `stage_*.toml`。公共默认值来自 `flat.toml`，手工训练可通过 `--config` 指定单独的实验配置。
- Stage 01 和 02 直接覆盖公共默认值。Stage 03、04 只继承 Stage 02 一层。四阶段解析后的参数与重构前逐项一致。
- 评测使用 [eval/profiles](../eval/profiles)，包括平地速度／上台阶、平地变高、下阶制动。各评测命令自带对应默认配置，也支持通过 `--config` 显式切换。
- 测试工况在 [测试夹具](../tests/config_cases.py) 中按行为定义。需要长期维护的场景再成为正式入口，调参运行用 `outputs/<run>/run_config.json` 记录。

## 复跑已退役的实验

复跑具体实验使用 checkpoint 和同目录的 `run_config.json`。原 TOML、多级继承和历史脚本可在 Git 提交 `dccc96f66717444dd047f7227334f04c2ae4d54c` 的仓库副本中运行。以下命令在仓库根目录查看旧清单或原文件。

```powershell
$archiveCommit = "dccc96f66717444dd047f7227334f04c2ae4d54c"
git ls-tree -r --name-only $archiveCommit -- training/configs
git show ($archiveCommit + ':training/configs/<原文件名>.toml')
```
