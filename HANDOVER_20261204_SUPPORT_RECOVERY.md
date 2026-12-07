# 轮腿腿长控制与抗扰训练交接

2026-12-04，仓库 `E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel`，分支 `feature/rma`。驻车攻关、硬件约束和原有阶段记录见 [上一版交接](HANDOVER_20261204.md)。

## 当前状态

**实机继续用 `calm_bonus/model_149.pt`。** 本轮改善了实机开环回放中的关节目标做功，也有候选改善了仿真留出扰动的回稳尾部。所有候选仍有至少一项回归问题。实机闭环的腿长余振尚未验证解决。

- 基线权重为 [model_149.pt](training/outputs/rma_park_calm_bonus_20261204/model_149.pt)，部署包为 [v02_rma_scratch_park_calm_bonus_model_149](deploy/host/bundles/v02_rma_scratch_park_calm_bonus_model_149)。本阶段产物用于训练和评测。
- 用户要求提升通用抗扰和腿长控制。用下踩日志定位问题，同时覆盖双侧下压、偏载、横滚、水平推力、持续载荷及扰动叠加。保护原有驻车、平地和地形能力。固件和通信协议受上一版交接的约束。
- 训练在 `hjcComputer` 通过 SSH 执行。远端训练和筛查均已结束。应用户要求停止了本机对第五轮检查点的驻车复核，当时尚未产出 `verification/parking.csv`。平地和转向结果已落盘。
- 本机工作树保留了前序和本阶段的未提交改动。远端作业运行于隔离快照，`hjcComputer` 上原仓库已有自己的工作区改动。续训时沿用隔离快照。
- 本机 `training/tests` 全量单测 80/80 通过，已覆盖 RMA 扰动掩码、横滚权重更新范围和恒定速率响应。

## 实机证据与仿真差距

使用 `deploy/host/logs` 中的三组 `dataset.npz` 和 `obs_500hz.npz`。

| 日志时间与后缀 | 实际用途 |
| --- | --- |
| `20261204_155639_*_punch` | `m149` 实机 RL 下踩，主体区间为 16–58 s |
| `20261204_155808_*_punch_lqr` | 本地 LQR 对照，5.48 s 之后为 LQR，56.94 s 退出 NORMAL |
| `20261204_112813_*_flat` | 同一 RL 包的平地行驶与静止参照 |

- 以最大腿压缩速度为零点，在后续 200–550 ms 统计。25 个 RL 事件与 27 个 LQR 事件的横滚角速度带内 RMS 中位数为 **0.668 与 0.073 rad/s**，左右腿高差带内 RMS 为 **5.32 与 0.64 mm**，频带为 8–16 Hz。RL 腿高差与横滚余振的主峰约 11 Hz。平地行驶同频带横滚约 0.025 rad/s。脚踩力无实测，RL 和 LQR 踩前左腿高度约差 26 mm。代表性匹配事件 RL 42.546 s 和 LQR 42.658 s 的首峰横滚角速度均约 5 rad/s，后段 RMS 仍为 0.71 与 0.073 rad/s。
- 回放 `m149` 时冻结 `gyro_x`，腿目标带内幅值下降约 57%。冻结横滚角、腿高、关节速度或 RMA 隐变量，影响更小。同期实测腿关节带内机械功率中位数为 +5.9 W。将关节目标固定在踩前位置后按同一条记录轨迹重算 PD，功率转负。该对照支持移动目标的反馈相位参与余振，实机开环回放只估计指令贡献，闭环响应仍需单独验证。
- 对齐时用 `dataset.obs_seq` 映射到 500 Hz MCU 时钟，再按零阶保持重构最近目标。关节 PD 拟合中，命令与反馈合计约 14 ms 的对齐效果较好。33.10 s 的最大关节力矩差在对齐后从 44.4 降为 6.4 N·m。该数值混合了发送与反馈对齐，纯执行器延迟尚未独立识别。Actor 为 50 Hz，MCU 关节 PD 为 500 Hz。
- 加重仿真载荷已覆盖约 40–55 mm 压缩和 40 N·m 限幅，直接角速度扰动把横滚峰值拉到约 3.4 rad/s。扫描腿阻尼倍率 0.65 至 1.30、目标滤波 2 至 18 ms 和标称及上界时延后，仿真后段带内横滚最大值仍约 0.077 rad/s，带内电机功率大多表现为耗散。实机带内持续正功和明显余振仍是主要 Sim2Real 缺口。

## 训练和筛查记录

以下目录均位于 `training/outputs`，远端目录名相同。保留指标按工况分组看中位数、P90、未回稳和跌倒数量。

| 轮次与产物 | 改动 | 结果 |
| --- | --- | --- |
| [首轮 PPO](training/outputs/rma_support_recovery_20261204_hjc) | 从 `m149` 做 50 轮 PPO，512 环境，多种载荷加恢复代价 | `model_10` 留出未回稳 2/96 → 4/96。驻车 0.8° 齿隙、上界时延的俯仰余振 P90 为 0.0175 → 0.0194 rad/s。平地 8/9 → 6/9，下台阶 52/64 → 50/64，复杂地形 36/64 → 34/64。 |
| [横滚历史衰减 PPO](training/outputs/rma_support_recovery_20261204_roll_history_b) | 固定其他 Actor 权重与编码器，只更新第一层的 5 个 `gyro_x` 历史列。保留恒定横滚角速度下的响应，加入 `m149` 动作保留损失。带中频衰减初值，5,120 环境共 25 轮。 | 实机开环约 11 Hz 腿目标幅值下降约 33%。仿真强载荷未回稳 0/72 → 16–17/72，腿高恢复误差 P90 约翻倍。过强的横滚历史衰减削弱闭环支撑纠偏。 |
| [回弹阻尼 PPO](training/outputs/rma_support_recovery_20261204_damping) | 从原始 `m149` 起步，去掉衰减初值。加入角速度扰动。Actor 的 PPO 梯度用于受扰窗口，正常样本用于动作保留。卸载 120 ms 后计入 7–16 Hz 带内平均正功代价。7,168 环境共 20 轮。 | 强载荷和角扰动各 72 例均无跌倒、无未回稳。第 10 轮权重强载荷回稳中位数 380 → 340 ms，P90 500 → 480 ms。实机开环回放的估算指令做功上升约 2%，部分仿真尾部指标也退化。 |
| [实机做功回放拟合](training/outputs/rma_support_recovery_20261204_work_replay) | 用 19 次实机扰动拟合，按时间段留出 6 次。三个对齐量为 10、14、18 ms。限制早期支撑、低频恢复、轮目标及正常工况动作变化，只更新同 5 个 Actor 历史列。 | 第 80 次更新的留出指令做功 15.71 → 12.45 W，约降 21%，正常样本动作误差约 0.0051 RMS。仿真角扰动回稳 P90 740 → 778 ms，适合作为候选初始化。 |
| [混合扰动续训](training/outputs/rma_support_recovery_20261204_mixed_replay) | 用回放 `model_80` 初始化混合扰动 PPO，正常样本仍锚定原始 `m149`。7,168 环境训 12 轮。 | `model_6` 留出未回稳 2/96 → 0/96，回稳 P90 454 → 440 ms，但腿高差余振 P90 0.156 → 0.178 mm，强角扰动回稳 P90 740 → 800 ms。`model_11` 强角扰动回稳中位数 330 → 400 ms。两者平地均保住 8/9，整批实机开环估算指令做功约降 19%。 |
| [保守权重组合](training/outputs/rma_support_recovery_20261204_conservative) | 基于 `m149` 仅混合上述两轮 Actor 第一层权重增量。 | `input/model_60.pt` 用 0.60 倍混合续训 `model_6` 增量和 0.30 倍阻尼 PPO `model_10` 增量。留出未回稳 2/96 → 0/96，回稳 P90 454 → 420 ms，腿高差余振 P90 0.156 → 0.150 mm。角扰动回稳与基线相同，为中位 330 ms、P90 740 ms，横滚余振 P90 0.0427 → 0.0448 rad/s，腿高恢复误差 P90 8.35 → 8.63 mm。完整回归仍待做。 |

## 训练实现和运行方式

- [腿部扰动与回弹代价](training/tasks/randomization/leg_roll_impact.py) 包含载荷、水平推力、角速度扰动和恢复代价。正功代价从目标卸载 120 ms 后起算，固定恢复计时，离地或滑走也继续计分。
- [横滚历史微调](training/rl/support_tuning.py) 约束 Actor 第一层的 5 个 `gyro_x` 历史列，投影保持恒定速率响应。`RmaPPO` 的正常样本动作保留和扰动梯度由配置启用。采用回放权重时将原始 Actor 锚点写入检查点 `infos.support_reference_actor`。
- [实机回放拟合入口](training/tools/rma_support_replay.py) 可直接复用 [回放输入](training/outputs/rma_support_recovery_20261204_work_replay/input/field_support_features.npz) 和 [拟合日志](training/outputs/rma_support_recovery_20261204_work_replay/replay.out.log)。输入含 Actor 特征、不同保持时延下的带内功率权重、正常样本和固定留出划分。
- [配对腿高评测](training/eval/leg_impact.py) 支持 `--support-suite screen|holdout|stress|angular`。评测采集 500 Hz 腿高、横滚、关节力矩与速度，并用同检查点、同工况的无载轨迹扣除自然转向和腿长差。
- Git 提交 `dccc96f` 中的 `training/configs/v02_rma_scratch_finetune_support_replay_damping.toml` 对应最新的 PPO 作业。各轮配置和权重都与对应 `run_config.json` 一起保留。

远端作业位于 `D:\RL_Stuff\wheel_leg_rl_parallel\training\outputs\manager-worker\executions\<作业名>`。使用 [训练台](training_manager/README.md) 的 `Node` 与快照流程。可在 SSH 路径下读 `status.json`、阶段输出、`artifacts\run_config.json` 和各阶段 CSV。训练从已验证的权重做新实验时用 `--init-checkpoint`，原作业断点续跑时用 `--resume`。

## GPU 批量实测

圆整值为短跑每轮吞吐中位数，连续训练视载荷强度和地形分布波动。

| 并行环境 | 步/秒 | 显存峰值 |
| ---: | ---: | ---: |
| 512 | 约 3,300 | — |
| 1,024 | 6,641 | 3,303 MiB |
| 2,048 | 9,967 | 4,008 MiB |
| 3,072 | 12,024 | 4,720 MiB |
| 5,120 | 13,792 | 5,299 MiB |
| 7,168 | 15,229 | 6,143 MiB |
| 8,192 | 15,759 | 6,623 MiB |

7,168 环境的完整作业后段约 14,400–14,600 步/秒。每环境采样 24 步，28 个 PPO 小批，每小批 6,144 样本。8,192 用 32 个小批保持相同小批尺寸，短测只快约 3.5%，7,168 留有更多显存余量。实测日志见 [7,168 日志](training/outputs/rma_support_recovery_20261204_damping/probe.out.log) 和 [8,192 日志](training/outputs/rma_support_recovery_20261204_perf_8192/bench.out.log)。

## 接手后的优先事项

1. 先解决仿真和实机回弹能量差距。用基线 `m149` 对齐首峰、腿压缩、扭矩限幅和卸载后的带内功率符号。现有角速度扰动主要补齐首峰。优先检查关节目标到实际扭矩的相位、有效阻尼和接触条件。保留一组强角扰动和一组混合扰动作为留出。
2. 把保守组合 `model_60` 作为下一次配对验证对象，重新测强载荷和角扰动的误差尾部。再过驻车多域齿隙、起停、变腿高、转向、低姿恢复、下台阶和复杂地形。第五轮的平地及转向复核见 [verification](training/outputs/rma_support_recovery_20261204_mixed_replay/verification)。候选须先通过完整回归，再做同站高、同扰动等级的实机 A/B。
3. 继续训练时从同一基线配对，按每个检查点的尾部结果筛选。保留现有 `park_calm_bonus` 激励和奖励。多测扰动方向、幅值、脉冲和持续载荷，避免把训练收窄成单一测试。单个仿真平均分、开环做功下降和无跌倒都只覆盖各自对应的验收指标。
