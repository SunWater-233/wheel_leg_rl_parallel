# 自研轮腿 V0.2 · Genesis 并行强化学习训练

基于 Genesis GPU 并行物理仿真与 RSL-RL PPO 的轮腿机器人训练框架，默认加载自研模型 [wheel_leg_ground.xml](assets/wheel_leg_xml_V0.2/wheel_leg_ground.xml)（500 Hz 物理步进 / 50 Hz 策略控制，6 处闭链由 12 条 `connect` 约束实现）。

动作空间依次控制 `hip_L`、`hip_R`、`hipknee_L`、`hipknee_R` 的目标位置和 `wheel_L`、`wheel_R` 的目标角速度，右侧镜像符号由环境统一处理；策略观测默认采用 28D 本体状态（支持 `actor_history_steps` 历史帧堆叠与非对称 Critic 地形/线速度观测）。

---

## 项目结构

```text
training/
├── main.py                  # CLI 入口（train / demo 参数解析与分发）
├── pyproject.toml           # uv 依赖与镜像配置
├── assets/                  # V0.2 / SCUT MJCF、CAD 网格与授权
├── configs/
│   ├── flat.toml            # 全局默认配置（所有可覆写参数的基线 schema）
│   ├── v02_sim2real_stage1_flat.toml     # Sim2Real 一阶段（平地 + 延迟 + 域随机化）
│   ├── v02_sim2real_stage2_robust.toml   # Sim2Real 二阶段（复杂地形 + 课程 + 外部扰动）
│   ├── v02_scut_stage1_flat_speed.toml   # SCUT 对齐一阶段（平地敏捷速度/小陀螺）
│   ├── v02_scut_stage2_terrain.toml      # SCUT 对齐二阶段（全地形贴地跑场）
│   ├── archive/             # 历史实验与消融配置归档
│   └── schema/              # TOML 加载（支持 extends 继承）、校验与 run_config.json 快照
├── robots/                  # 纯机器人硬件抽象（无任务/奖励耦合）
│   ├── v02/                 # spec.py 单一常量源、Genesis 适配器、闭链姿态求解、固件自起移植
│   └── scut/                # SCUT Wheelbipe V14.2 参考适配器
├── tasks/                   # RL 环境与可组合任务模块
│   ├── base_env.py          # FlatEnv（VecEnv 步进、动作/IMU 延迟缓冲、姿态终止）
│   ├── locomotion_env.py    # WheelLegLocomotionEnv 编排器
│   ├── terrains/            # 混合/SCUT/过渡高度场与视觉材质
│   ├── commands/            # SpecialMode / 地形指令 / 航向锁 / 摩擦圆 / 旧版机动
│   ├── rewards/             # 华南虎 V14 Rough-v1 奖励与制动俯仰代价
│   ├── randomization/       # 动力学域随机化与外部扰动事件（push/wrench/air_drop）
│   ├── observations.py      # 观测拼装、传感器噪声、IMU 延迟与历史帧
│   ├── recovery.py          # 低位断电落地恢复训练子任务
│   └── metrics.py           # 回合指标统计与自适应地形课程
├── rl/                      # 训练与策略推理核心（runner / checkpoint / trainer / evaluator）
├── eval/                    # 验收评测套件（共享 harness + 过坎/平地升降/复杂地形/过渡制动等）
├── viz/                     # 实时网页监控、Genesis 键鼠驾驶、斜坡规划、视频录制与 sim_logger
├── scripts/                 # Colab 一体化远程训练脚本（colab_train.*）、资产转换与旧脚本归档
├── tests/                   # 单元测试（unittest）
├── envs/ & tools/           # 向后兼容 re-export 壳（旧命令与旧 import 保持可用）
└── outputs/                 # 本地训练产物、checkpoint、TensorBoard 日志与回放视频（不入库）
```

---

## 快速开始

以下命令在 `wheel_leg_rl_parallel/training` 下执行：

```powershell
uv sync --locked

# 1. 脚本控制器冒烟 + 录制 CAD 网格视频
uv run --locked main.py demo --num-envs 4 --seconds 5 --video outputs/wheel_leg_v02.mp4

# 2. 运行全部单元测试
uv run --locked python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 主线训练流程（Sim2Real）

### RMA 驻车实验

RMA 配置继承 Stage 4 驻车训练。Actor 和原驻车估计器继续使用 5 帧观测，工况估计器使用 25 帧。Teacher 以仿真中的质量、质心、摩擦、阻尼倍率和延迟为输入，Student 只读取能在实车上构造的本体观测与动作历史。

1. 用 `v02_rma_teacher.toml` 从已有的驻车 checkpoint 热启动 PPO。
2. 用 `v02_rma_student.toml` 和 `--init-checkpoint` 加载 Teacher 的权重。固定策略，采集 Student 自己控制时的历史，并监督训练估计器。
3. 可用 `v02_rma_finetune.toml` 从 Student 权重热启动，继续用估计出的工况训练 PPO。

Student 和 finetune checkpoint 支持现有的 NumPy 导出到部署包。对比 `Loss/rma_latent_mae` 和常量基准 `Loss/rma_constant_latent_mae`，再用 `eval.parking_stability` 比较驻车。仿真通过后按实际腿高匹配的 500 Hz 实车数据验收。

### RMA 从头训练

平地 Teacher 从随机权重和新建 Adam 开始，先训练平衡、跟踪及起停。地形 Teacher 接着扩大到 v3 的地形配比和动力学分布，Student 在同一课程中冻结策略并训练历史编码器。前三阶段使用相同的观测、动作和网络结构。

Teacher 使用初始学习率 `1e-4`、目标 KL `0.01` 和每环境每轮 24 步。KL 调度更新主干学习率，Teacher 编码器保留配置倍率与 `3e-4` 下限。TensorBoard 记录 `Loss/rma_backbone_lr`、`Loss/rma_teacher_lr` 和 `Loss/rma_adapter_lr`。

```powershell
$run = "outputs/rma_scratch"
uv run --locked main.py train --config configs/v02_rma_scratch_teacher_flat.toml --num-envs 512 --iterations 800 --output "$run/teacher_flat"
uv run --locked main.py train --config configs/v02_rma_scratch_teacher_terrain.toml --init-checkpoint "$run/teacher_flat/model_799.pt" --num-envs 512 --iterations 800 --output "$run/teacher_terrain"
uv run --locked main.py train --config configs/v02_rma_scratch_student.toml --init-checkpoint "$run/teacher_terrain/model_799.pt" --num-envs 512 --iterations 200 --output "$run/student"
```

上面的轮数是首轮预算。平地 Teacher 验证平衡、起停和回转后进入地形阶段，地形 Teacher 先跑驻车和复杂地形评测再蒸馏。分阶段用 `--init-checkpoint` 传递策略权重并新建优化器。同一阶段用 `--resume` 恢复 PPO、Student 优化器以及已创建的 Teacher 辅助重构头和优化器。

Student 和 v3 使用相同的评测工况，逐项对比粗糙坡倒车横偏与出道、`0.18 m` 腿高倒车横坎跌倒、48 域抗推、30 秒驻车和分档回转。根据 Student 的评测结果，可用 `v02_rma_scratch_finetune.toml` 继续小步长微调，或直接导出 Student。

### 本机训练与续训

```powershell
# 一阶段：平地敏捷 + 执行器/IMU 延迟 + 域随机化
uv run --locked main.py train --config configs/v02_sim2real_stage1_flat.toml --num-envs 1024 --iterations 800 --output outputs/v02_sim2real_stage1 --live-port 6007

# 二阶段：从一阶段权重热启动（--init-checkpoint 使用新优化器，自动零填充新增维度）
uv run --locked main.py train --config configs/v02_sim2real_stage2_robust.toml --init-checkpoint outputs/v02_sim2real_stage1/model_800.pt --num-envs 1536 --iterations 1200 --output outputs/v02_sim2real_stage2 --live-port 6007 --live-stream --live-fps 8

# 断点续训（保留优化器与迭代编号，自动读取同目录 run_config.json）
uv run --locked main.py train --resume outputs/v02_sim2real_stage2/model_500.pt --iterations 500 --output outputs/v02_sim2real_stage2_resume
```

配置文件支持 `extends = "base_name.toml"` 继承同目录或 `training/` 相对路径的父配置，只需写差异项；每次训练仍会将展平后的完整配置写入 `outputs/<run>/run_config.json`，保证部署导出与复现兼容。

### 用 LQR+LESO 实测结果微调驻车

`v02_sim2real_stage4_park_leso.toml` 从部署过的 yaw damping `model_80.pt` 热启动。平地的固定腿高驻车比例为 35%，剩余平地回合中有 30% 练习短推和松杆，松杆停留 6–12 s。驻稳且双轮着地、腿高指令稳定时增加以 7 Hz 为中心的俯仰角速度代价，保留原来的转向和平地以外场景。动作接口仍为 50 Hz 腿关节位置与轮速目标。CDC 记录的反馈力矩用作响应参考，无法直接监督这六个动作。

```powershell
$deployed = "outputs/manager/runs/992fe9139cb8/artifacts/model_80.pt"
$run = "outputs/v02_s4_park_leso"
uv run --locked main.py train --config configs/v02_sim2real_stage4_park_leso.toml --init-checkpoint $deployed --num-envs 512 --iterations 80 --output $run
```

从每 10 轮保存的 checkpoint 中筛选，和部署版在标称及上限延迟下比较平地静止、双向短推、12 N 扰动恢复，再复查双向原地回转和下阶制动。

```powershell
$candidate = "$run/model_79.pt"
uv run --locked python -m eval.parking_stability $deployed $candidate --timing-profile nominal --output "$run/parking_nominal.csv"
uv run --locked python -m eval.parking_stability $deployed $candidate --timing-profile upper --output "$run/parking_upper.csv"
uv run --locked python -m eval.yaw_stability $deployed $candidate --timing-profile hw20ms --output "$run/yaw_hw20ms.csv"
```

实车对照使用无故障常规模式、近零速指令和 0.20 m 腿高指令。每次松杆后等待 1 s，再取 4 s。首轮候选门槛为俯仰角速度全带 RMS ≤ 0.030 rad/s、6–8 Hz RMS ≤ 0.015 rad/s、20–25 Hz RMS ≤ 0.006 rad/s。用地面标记复查位置漂移，并检查回转跟踪。两份原始日志的左右实测腿长各差约 2 cm，复测时记录实际腿长，腿高校准单独验证。仿真指标用于候选排序，门槛以 500 Hz 实车采样为准。

```powershell
uv run --locked python -m eval.hardware_parking ../deploy/wheel_leg_deploy/Tools/Data/lqr_sa_down.csv --rl-observations ../deploy/host/logs/20261130_124957_s4r200_g100_flat_yaw_dump/obs_500hz.npz
```

### Colab 远程训练与本机监控（`colab_train.*`）

通过 WSL `google-colab-cli` 封装 GPU 申请、本地未提交改动覆盖、权重上传、`uv sync`、单元测试、`tmux` 后台训练与防 HTTP 429 自动重连端口转发（脚本位于 [scripts/colab_train.cmd](scripts/colab_train.cmd)，`tools/colab_train.cmd` 保留兼容转发）：

```powershell
# 1. 一键分配 GPU、同步代码、跑单测、启动训练并转发监控到本机浏览器
.\training\scripts\colab_train.cmd up --session wheel-leg-s2r --gpus "L4 A100 T4" --config configs/v02_sim2real_stage2_robust.toml --num-envs 2048 --iterations 1200 --init-ckpt training/outputs/v02_scut_stage2_scut_aligned/model_1600.pt

# 2. 单独开启/重连监控转发：http://127.0.0.1:8765/ (实时画面) 与 http://127.0.0.1:6006/ (TensorBoard)
.\training\scripts\colab_train.cmd tunnel --session wheel-leg-s2r

# 3. 查看远端 GPU、tmux、checkpoint 列表与日志尾部
.\training\scripts\colab_train.cmd status --session wheel-leg-s2r

# 4. 拉回最新（或指定）checkpoint 与 run_config.json 到本地 training/outputs/
.\training\scripts\colab_train.cmd pull --session wheel-leg-s2r --run-name v02_sim2real_stage2_robust

# 5. 查看算力余额 / 停止实例释放计费
.\training\scripts\colab_train.cmd usage
.\training\scripts\colab_train.cmd stop --session wheel-leg-s2r
```

多机调度也可直接通过同仓库根目录的 [training_manager/](../training_manager) 进行任务排队与远程拉取。

---

## 回放驾驶、实时日志与验收评测

### 1. Genesis 键盘驾驶与实时遥测

```powershell
# 原生 Genesis 窗口键鼠驾驶（W/S 前后、A/D 转向、Z/X 连续腿高、Space 刹停、R 复位）
# 倒地默认触发固件 RESCUE -> GETUP 自起并交还策略控制（加 --fall-reset 可恢复旧复位行为）
uv run --locked main.py demo --checkpoint outputs/<run>/model_1200.pt --keyboard --speed 2.5

# 全赛道自由驾驶
uv run --locked main.py demo --checkpoint outputs/<run>/model_1200.pt --keyboard --free-drive

# 指定地形与难度回放（支持 flat / slope / inv_slope / rough / bars / stairs / rough_slope / staggered_bars / single_side_bars_left|right / speed_bump）
uv run --locked main.py demo --checkpoint outputs/<run>/model_1200.pt --surface single_side_bars_left --terrain-variant 3 --speed -0.55 --height 0.20 --viewer

# 远程网页键鼠回放（配合 SSH -L 6007:127.0.0.1:6007）
uv run --locked main.py demo --checkpoint outputs/<run>/model_1200.pt --live-port 6007 --keyboard
```

每次 `main.py demo` 默认将 env 0 的 50 Hz 遥测与跌倒事件记录到 `outputs/sim_logs/<timestamp>_<run>/`（`telemetry.csv`、`events.log`、`incidents/fall_XXX.html`、`summary.json`）；可用 `--sim-log DIR` 指定路径或 `--no-sim-log` 关闭。

### 2. 自动化验收对比套件（`eval/`）

```powershell
# 平地升降、启停换向与低位恢复对比
uv run --locked python -m eval.flat_height --config configs/archive/v02_sim2real_flat_height.toml --output outputs/flat_acceptance.csv CKPT_A CKPT_B

# 单凸条过坎 -> 停稳 -> 倒车跟踪验收
uv run --locked python -m eval.bump --checkpoint outputs/<run>/model_1200.pt --output outputs/bump_acceptance.csv

# 曲面减速带（双轮 / 仅左轮 / 仅右轮）对比
uv run --locked python -m eval.terrain_obstacle --output outputs/obstacle.csv --trace outputs/obstacle_trace.csv CKPT_A CKPT_B

# 复杂地形全赛道通过率对比
uv run --locked python -m eval.complex_terrain --output outputs/complex.csv CKPT_A CKPT_B
```

> 兼容提示：旧的 `python -m tools.*_acceptance` 调用路径已通过薄壳保留，行为与 `eval.*` 完全一致。

### 3. 导出实机部署 Bundle

```powershell
python ../deploy/host/export_policy.py --checkpoint outputs/<run>/model_1200.pt
```

### 4. TensorBoard 与 SCUT 参考模型

```powershell
uv run --locked tensorboard --logdir outputs --host 127.0.0.1 --port 6006
uv run --locked main.py demo --robot scut
uv run --locked python -m scripts.convert_wheelbipe
```
