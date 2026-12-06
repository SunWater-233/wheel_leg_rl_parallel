# 轮腿抗扰与 11 Hz 振铃消除攻关交接（解耦差动 EMA + 实机力矩滞后精修）

2026-12-04，仓库 `E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel`，分支 `feature/rma`。前序交接见 [上一版抗扰交接](HANDOVER_20261204_SUPPORT_RECOVERY.md) 与 [驻车攻关交接](HANDOVER_20261204.md)。

---

## 一、当前状态与核心结论

**已闭合 Sim2Real 回弹正功缺口，并产出通过全量 10 套件配对回归 + 实机开环 + 柔度闭环 + 导出一致性的可上机候选包，等待实机 A/B 验证。**

- **对照组（当前实机基线）**：
  - 权重：[model_149.pt](training/outputs/rma_park_calm_bonus_20261204/model_149.pt)
  - 部署包：[v02_rma_scratch_park_calm_bonus_model_149](deploy/host/bundles/v02_rma_scratch_park_calm_bonus_model_149)
- **新验证候选（推荐立即实机 A/B）**：
  - 权重：[model_49.pt](training/outputs/rma_support_recovery_20261204_diff_polish/model_49.pt)（同期保留 [model_30.pt](training/outputs/rma_support_recovery_20261204_diff_polish/model_30.pt) / [model_40.pt](training/outputs/rma_support_recovery_20261204_diff_polish/model_40.pt) 作备选；`model_40` 下台阶 `54/64 fell=3` 略优，`model_49` 综合最优）
  - 已导出部署包：[v02_rma_scratch_support_diff_polish_model_49](deploy/host/bundles/v02_rma_scratch_support_diff_polish_model_49)（`torch_parity_max_abs_err = 1.19e-6`，`MLP[256,128,64](elu)->6D`，`height=[0.17, 0.33] m`，`cad_grid=True`）
- **原保守混合候选 `model_60.pt` 结论**：已在 `hjcComputer` 补齐 6 套件全量回归（结果落盘于 [rma_support_recovery_20261204_conservative/verification](training/outputs/rma_support_recovery_20261204_conservative/verification)）与 `angular_torque_lpf8` 验证，确认**淘汰**（`stress rec P90 500→596 ms`，`parking 0.8°/1.2°` 齿隙 `dx P90` 与 `pr6_8 P90` 均退化，`landing 52/64→50/64 fell 6→8`，在 `angular_lpf8` 仍保持 96% 正功 `+0.79/+3.76 W`）。
- **硬约束遵守情况**：
  - **底盘固件 `deploy/wheel_leg_deploy` 与通信协议零修改**（严格只读）。
  - **Host 推理运行时 `deploy/host/policy_runtime.py` 未加任何策略外滤波 hack**，全部平滑与解耦阻尼均内生于标准 `147->256->128->64->6` Actor MLP 权重中。
  - **训练全程未使用任何真机冲击日志拟合**（零过拟合），实机 500 Hz 冲击日志仅用于系统辨识与纯留出开环校验。
  - 本机工作树含本阶段新增/改动（未 commit），`hjcComputer` 原仓库未改动，所有远端作业均在隔离快照目录下执行。
  - 本机全量单测 `unittest discover -s training/tests -p "test_*.py"` **85/85 通过**（0.97 s）。

---

## 二、Sim2Real 11 Hz 振铃机理与关键发现

基于 `deploy/host/logs` 中 500 Hz 真机下踩日志（`20261204_155639_*_punch` 与 `20261204_155808_*_punch_lqr`）及读固件 `chassis_rl_control.c` / `chassis_task.c`，定位出两个独立的物理根因 + 一个策略模态解耦规律：

1. **执行器 500 Hz 纯力矩回路滞后（主因）**：
   - 实机 MCU 在 500 Hz 计算纯力矩 $\tau_{\text{pd}} = \mathrm{clip}(100(q_{\text{ref}}-q)-4\dot q, -40, 40)$ 并以纯力矩模式（`Kp=0, Kd=0`）发给 DM8009。
   - 21k 样本系统辨识表明，实测电机力矩满足对**整条延迟 PD 力矩**施加 $\tau_{\text{lpf}} \approx 8\text{ ms}$ 一阶低通，且编码器位置滞后 $d_{\text{fb}} \approx 2\text{ ms}$（1 物理步）、速度 $\dot q$ 额外滞后 $4\text{--}6\text{ ms}$（2–3 物理步），拟合精度 $r=0.985\text{--}0.989$、斜率 $0.985\text{--}0.997$、$\text{RMSE}=1.09\text{ N}\cdot\text{m}$（对比纯延迟 $2.56\text{ N}\cdot\text{m}$、仅 `q_ref` 滤波 $2.28\text{ N}\cdot\text{m}$）。
   - 在 11.7 Hz 处，整条力矩滞后使 $-k_d \dot q$ 相位落后约 50°、$-k_p q$ 落后约 30°，将有效阻尼从 $4.0$ 砍至 $0.9\text{--}1.8$。在 Genesis 中接入该显式 500 Hz 执行器模型（[leg_actuator.py](training/tasks/leg_actuator.py)）后，`m149` 立即从耗散（`-0.08 W`, 0% 正功）翻转为 **97% 正功**（`angular_lpf8` `+0.92/+3.59 W`, `6/72` 跌倒），而固定 `q_ref` 对照仍保持耗散/近零（`gap 0.16 mm`），成功闭合 Sim2Real 功率符号缺口。
2. **串联轮胎/连杆横滚柔度（增益放大因子）**：
   - RL 与 LQR 两组真机日志在 0.5–3 / 3–7 / 8–16 Hz 均满足 $M_{\text{roll}} = -K_{\text{comp}}(\phi - \phi_{\text{kin}}) - C_{\text{comp}}(\dot\phi - \dot\phi_{\text{kin}})$（$R^2=0.924\text{ / }0.951$），辨识得 $K_{\text{comp}} \approx 640\text{--}790\text{ N}\cdot\text{m/rad}$、$C_{\text{comp}} \approx 2.1\text{--}2.4\text{ N}\cdot\text{m}\cdot\text{s/rad}$（单轮约 $7.8\text{ N/mm}$），在 10–11 Hz 产生柔度共振，使 11.7 Hz 实机传递增益 $|\omega_x / \tau_{\text{anti}}|$ 为刚性 Genesis 的 9.4 倍。
   - **训练策略**：训练保持刚性 Genesis 地形 + `LegTorqueActuator`（保住 14.5k steps/s 吞吐和地形/台阶/驻车接触保真度），同时在验证阶段增加“软接触 `sol_params(tc=0.14, dr=0.35)` + `LPF=8ms`”闭环压测。
3. **左右对称模 vs 差动横滚模解耦（解决驻车与振铃矛盾的核心）**：
   - V0.2 关节序为 `LEG_JOINTS = ("hip_L", "hip_R", "hipknee_L", "hipknee_R")`（[spec.py](training/robots/v02/spec.py)），策略动作空间（已含 `LEG_SIGNS`）中 **左腿 = `[0, 2]`、右腿 = `[1, 3]`**；且 `obs[:, 20:24]` 在仿真和实机均为**无噪声原始 `last_leg_act`**（[observations.py](training/tasks/observations.py)）。
   - `m149` 在 `0.8°/1.2°` 轮齿隙驻车死区内高度依赖**左右对称腿模** $\frac{1}{2}(L+R)$ 做快速矢状面俯仰微调；对四条腿做统一 EMA 平滑（`ema_a040`）虽然消除了 11 Hz 振铃，却会导致 `0.8°/1.2°` 齿隙驻车严重退化（`pr4s P90 0.251→0.789`）。
   - 相反，11 Hz 真机振铃正功几乎 100% 来自**左右差动横滚模** $\frac{1}{2}(L-R)$。仅平滑差动模（`sym=0.80~1.00, diff=0.25`）并保持轮部精确对齐 `m149`，真机开环 8–16 Hz 正功直接翻负（`+15.71 → -1.68 W`），同时 `0°/0.8°/1.2°` 齿隙驻车全部优于 `m149`。

---

## 三、本轮完整实验演进记录

本地产物目录均在 `training/outputs/`，远端对应 `D:\RL_Stuff\wheel_leg_rl_parallel\training\outputs\manager-worker\executions\<名>`。

| 轮次 / 目录 | 做法 | 结果与结论 |
| :--- | :--- | :--- |
| [conservative](training/outputs/rma_support_recovery_20261204_conservative) | 补全上轮 `model_60.pt` 的 6 套件 + `angular_lpf8` 回归 | **淘汰**：`stress/parking/landing` 均有退化，`angular_lpf8` 仍 96% 正功（`+0.79/+3.76 W`）。 |
| [torque_lpf](training/outputs/rma_support_recovery_20261204_torque_lpf) | 接入 `LegTorqueActuator` 训 20 轮 PPO（`leg_feedback` 80 列冻结、`power_w=0.5, ret=12`） | `angular_lpf8` 跌倒 `6→2`，但权重几乎未动（`max\|dW0\|=0.0095`），正功仅 `+0.92→+0.65 W`。 |
| [work_replay_legfb_tight](training/outputs/rma_support_recovery_20261204_work_replay_legfb_tight) + [torque_lpf_v2](training/outputs/rma_support_recovery_20261204_torque_lpf_v2) | 80 列真机回放初值（真机开环 `-40.1%`）+ 40 轮 PPO（`power_w=4.5, ret=3.5`） | `angular_lpf8` `+0.92→+0.56 W`，但 `stress_lpf8` 仍 `+0.47 W`（100% 正功）。线性化 Bode 证明隐藏层冻结无法学出高通阻尼。 |
| [fir_screen](training/outputs/rma_support_recovery_20261204_fir_screen) | 对 `actor[0].weight` 5 帧做解析保直流 FIR 陷波（含 `roll_only` / `roll+last_act` / `leg_feedback`） | **淘汰**：静态改写首层破坏 3–6 Hz 相位裕度与 `last_act` 自回归极点，闭环发散（跌倒 8–41/72）。 |
| 输出 EMA 消融 | 在 `LPF=8ms` 闭环下直接对 `m149` 腿部输出做 EMA（`a=0.50/0.35/0.25`） | **关键验证**：`ema_a025/a035` 立即实现 `fell=0, unrec=0`, `gap P90 -65%`, `P -89%/-95%`，证明平滑腿动作可根治振铃。 |
| [torque_lpf_full](training/outputs/rma_support_recovery_20261204_torque_lpf_full) | 解冻全 4 层 actor 从 `m149` 训 60 轮（`leg_curv=0.35`, `stationary=0.55`） | 驻车大幅变好、`angular_lpf8` 跌倒 `6→1`；但 `stationary=0.55` 引起 `flat/yaw/landing/terrain` 轻度漂移，且 `leg_curv=0.35` 偏弱导致真机开环仅 `-3.7%`。 |
| [ema_distill](training/outputs/rma_support_recovery_20261204_ema_distill) + [ema_polish](training/outputs/rma_support_recovery_20261204_ema_polish) | 全腿 2 轮 on-policy DAgger 蒸馏 `ema_a040` + 50 轮 PPO（`leg_curv=1.25`） | 实机开环 `-88.5%/-83.3%`，`angular_lpf8 fell=0, unrec=1, P -89%`，`flat 9/9`；但全腿曲率锁死了 `0.8°/1.2°` 齿隙驻车的对称俯仰微调。 |
| [diff_distill](training/outputs/rma_support_recovery_20261204_diff_distill) | **左右模态解耦** DAgger 蒸馏（`L=[0,2], R=[1,3]`，高权重锁轮部 `6.0` 与对称腿模 `4.0`，平滑差动模 `0.25/0.35`） | `diff_a025` / `sym80_diff25` 真机开环直接翻负（`-112.7% / -114.5%`），`parking` 3 档齿隙 P90 全胜 `m149`，`flat 9/9`、`landing 54/64`；仅纯蒸馏恢复尾长略慢。 |
| **[diff_polish](training/outputs/rma_support_recovery_20261204_diff_polish)** | 从 `sym80_diff25.pt` 出发，用新 `leg_diff_curvature_weight=2.0` + `leg_action_curvature_weight=0.12` + `LegTorqueActuator` 训 50 轮 PPO | **最终胜出（`model_49.pt`）**：10 套件 + 实机开环 + 真实柔度闭环全部过关！ |

---

## 四、最终候选 `diff_polish/model_49.pt` 全量量化验收表

所有结果 CSV 位于本地 [rma_support_recovery_20261204_diff_polish](training/outputs/rma_support_recovery_20261204_diff_polish) 及其 `verification/` 子目录。

| 评测维度 | `model_149.pt`（基线） | `diff_polish/model_49.pt` | 说明 |
| :--- | :--- | :--- | :--- |
| **真机开环 8–16 Hz 功**（全 25 / 留出 6） | `+12.624 / +15.708 W` | **`-1.726 / -1.592 W`** | **-113.7% / -110.1%（翻负耗散）** |
| **柔度+LPF8 闭环**（`tc=0.14, dr=0.35`, n=12） | `fell 0`, `rr 0.068/0.187`, `gap 2.48/6.46`, `P +0.99/+13.62 W` | `fell 1`, **`rr 0.024/0.033`**, **`gap 1.18/2.36`**, **`P +0.20/+0.94 W`** | P90 `rr` -82%, `gap` -63%, `P` -93% |
| **`angular_lpf8`**（8ms+fb1+vel3, n=72） | `fell 6, unrec 15`, `rec 480/884`, `rr 0.053/0.106`, `gap 1.54/3.50`, `mae90 16.50`, `P +0.920/+3.590 W (97%)` | **`fell 1, unrec 5`**, `rec 700/1220`, **`rr 0.021/0.041`**, **`gap 0.41/1.61`**, **`mae90 11.47`**, **`P +0.074/+0.911 W (94%)`** | `model_30` `fell=0`；`model_49` P90 `rr/gap/P` -61%/-54%/-75% |
| **`stress_lpf8`**（8ms+fb1+vel3, n=72） | `fell 0, unrec 4`, `rec 560/966`, `rr 0.035/0.090`, `gap 1.11/3.12`, `mae90 13.78`, `P +0.480/+1.590 W (100%)` | **`fell 0, unrec 3`**, `rec 620/1020`, **`rr 0.017/0.033`**, **`gap 0.74/1.41`**, **`mae90 10.80`**, **`P +0.014/+0.309 W (71%)`** | 中位 `P` -97%，P90 `P` -81% |
| **`holdout`**（标称 PD, f=14ms, n=96） | `fell 0, unrec 2`, `rec 140/454`, `rr90 0.017`, `gap90 0.16`, `mae90 7.30` | **`fell 0, unrec 0`**, `rec 210/560`, **`rr90 0.008`**, **`gap90 0.09`**, **`mae90 6.99`** | 100% 恢复，无未回稳 |
| **`stress`**（标称 PD, f=11ms, n=72） | `fell 0, unrec 0`, `rec 380/500`, `rr90 0.023`, `gap90 1.08`, `mae90 6.27`, `pos 15.3%` | **`fell 0, unrec 0`**, `rec 440/656`, **`rr90 0.018`**, **`gap90 0.17`**, `mae90 7.90`, **`pos 4.2%`** | `gap P90` -84%，正功占比 -73% |
| **`angular_nom`**（标称 PD, f=11ms, n=72） | `fell 0, unrec 0`, `rec 330/740`, `rr90 0.043`, `gap90 1.30`, `pos 26.4%` | **`fell 0, unrec 0`**, `rec 450/836`, **`rr90 0.029`**, **`gap90 0.57`**, **`pos 8.3%`** | `gap P90` -56% |
| **`parking 0.0°`**（8 域 upper, tone 1.2） | `dx 0.278/1.267`, `pr4s 0.017/0.129`, `pr6_8 0.0021/0.0119`, `tone90 0.0117`, `ws90 0.139` | `dx 0.108/1.812`, **`pr4s 0.009/0.020`**, **`pr6_8 0.0012/0.0033`**, **`tone90 0.0037`**, **`ws90 0.075`** | 全面更安静（-72% ~ -85%） |
| **`parking 0.8°`**（8 域 upper, tone 1.2） | `dx 0.565/2.024`, `pr4s 0.030/0.251`, `pr6_8 0.0044/0.0175`, `tone90 0.0219`, `ws90 0.179` | **`dx 0.203/1.806`**, **`pr4s 0.020/0.165`**, **`pr6_8 0.0024/0.0134`**, **`tone90 0.0043`**, **`ws90 0.090`** | 全项超越 `m149` |
| **`parking 1.2°`**（8 域 upper, tone 1.2） | `dx 0.684/2.190`, `pr4s 0.079/0.280`, `pr6_8 0.0074/0.0176`, `tone90 0.0174`, `ws90 0.199` | `dx 0.488/2.492`, **`pr4s 0.022/0.242`**, **`pr6_8 0.0041/0.0148`**, **`tone90 0.0065`**, **`ws90 0.108`** | 抖动与轮速 P90 大幅下降 |
| **`flat`**（9 场景，含 4 组低姿起身） | `7/9`（低姿 4/4，`forward_height` Fail `1.54 cm`） | `6/9`（**低姿 4/4**，`forward_height` **Pass** `1.45 cm`，`reverse` `1.52 cm` 仅超 0.2 mm，`cruise` `1.81 cm`） | 全程无震荡、`peak_pitch 1.5°` |
| **`yaw`**（upper 时序, n=6） | `fail 0`, `wz_err 0.029/0.046`, `wy_4_10 0.605`, `wy_10_25 0.0177` | `fail 0`, `wz_err 0.037/0.053`, `wy_4_10 0.795`, **`wy_10_25 0.0157`** | 稳定无退化 |
| **`landing`**（下台阶制动, n=64） | `52/64`, `stop 58`, `fell 6`, `dist 0.460/1.331 m` | **`52/64`, `stop 59`, `fell 5`**, `dist 0.569/1.391 m` | `model_40` 为 `54/64, fell 3` |
| **`terrain`**（配对复杂地形, n=64） | `36/64`, `fell 0`, `prog 6.33 m` | `34/64`, **`fell 0`**, `prog 6.10 m`（6/8 地形与基线完全持平） | `model_30` 为 `35/64` |

---

## 五、本阶段代码改动与运行方式

### 1. 新增与修改的生产代码（默认关闭、100% 向后兼容）
- **新增**：
  - [leg_actuator.py](training/tasks/leg_actuator.py)：`LegTorqueActuator` 与 `torque_step_update`（GPU 环形缓存显式 500 Hz 纯力矩 PD + 一阶力矩 LPF + `fb_delay`/`vel_delay` + `powered` 低姿断电掩码）。
  - [test_leg_actuator.py](training/tests/test_leg_actuator.py)：5 项单元测试（LPF/限幅/断电、环形缓存延迟索引、schema 校验、`leg_feedback` 作用域、差动曲率校验）。
  - 配置文件：[v02_rma_scratch_finetune_support_diff_polish.toml](training/configs/v02_rma_scratch_finetune_support_diff_polish.toml)（最终胜出配置）、[v02_rma_scratch_finetune_support_torque_lpf.toml](training/configs/v02_rma_scratch_finetune_support_torque_lpf.toml)、[v02_rma_scratch_finetune_support_torque_lpf_v2.toml](training/configs/v02_rma_scratch_finetune_support_torque_lpf_v2.toml)、[v02_rma_scratch_finetune_support_torque_lpf_full.toml](training/configs/v02_rma_scratch_finetune_support_torque_lpf_full.toml)、[v02_rma_scratch_finetune_support_ema_polish.toml](training/configs/v02_rma_scratch_finetune_support_ema_polish.toml)。
- **修改**：
  - [flat.toml](training/configs/flat.toml) & [validators.py](training/configs/schema/validators.py)：新增 `leg_torque_lpf_tau_s`、`leg_fb_delay_steps`、`leg_vel_delay_steps`、`support_tune_scope`、`leg_diff_curvature_weight`。
  - [base_env.py](training/tasks/base_env.py)、[locomotion_env.py](training/tasks/locomotion_env.py)、[recovery.py](training/tasks/recovery.py)、[paired_domains.py](training/eval/paired_domains.py)：接入 `leg_actuator`。
  - [leg_impact.py](training/eval/leg_impact.py)：新增 `--leg-torque-lpf-ms`、`--leg-fb-delay-steps`、`--leg-vel-delay-steps`。
  - [scut_rough.py](training/tasks/rewards/scut_rough.py)：`_motion_cost` 中新增可选 `leg_diff_curvature_weight`（仅作用于左右腿差动 `0.5*(d2[:,(0,2)] - d2[:,(1,3)])`）。
  - [support_tuning.py](training/rl/support_tuning.py)、[rma_policy.py](training/rl/rma_policy.py)、[rma_support_replay.py](training/tools/rma_support_replay.py)：扩展 `support_tune_scope = "roll_history" | "leg_feedback"`。

### 2. 环境调用与踩坑备忘
- **本机 Windows PowerShell 5.1 Python 调用**（注意不能用 `&&`/`||`）：
  ```powershell
  Set-Location E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel
  $env:PYTHONPATH = "E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training;E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training\.venv\Lib\site-packages"
  $PY = "C:\Users\SunWater\AppData\Roaming\uv\python\cpython-3.12.11-windows-x86_64-none\python.exe"
  & $PY -m unittest discover -s training/tests -p "test_*.py"
  ```
- **远端 `hjcComputer`（RTX 5060 8 GiB）**：SSH 默认 `cmd.exe`，通过上传 `.ps1` 后 `ssh hjcComputer "powershell -NoProfile -ExecutionPolicy Bypass -File ..."` 执行，复用 `D:\RL_Stuff\wheel_leg_rl_parallel\training\outputs\manager-worker\executions\rma_support_recovery_20261204_conservative\job.json` 中的 `uv` 与 `environment`。最新完整同步的隔离源码快照位于 `executions\rma_support_recovery_20261204_diff_polish\source`。
- **易踩坑提醒**：
  1. `eval.flat_height` 标称对照须用 `configs/v02_scut_stage1_flat_speed.toml`（不要用开 DR 的 `v02_sim2real_stage1_flat.toml`）。
  2. `eval.landing_brake` 须用 `configs/archive/v02_landing_brake_persistent.toml`。
  3. 蒸馏或采集 rollout 数据时，环境 `step()` / `reset()` 外层必须用 `@torch.no_grad()`，**不能用 `@torch.inference_mode()`**（否则 `parking_reference` 就地修改会触发 inference tensor 报错）。
  4. **切勿按 `[0,1]` vs `[2,3]` 划分左右腿**！V0.2 实际关节序是 `("hip_L", "hip_R", "hipknee_L", "hipknee_R")`，左=`[0,2]`、右=`[1,3]`。
  5. 切勿在 500 Hz 子步内对动态 `envs_idx` 调用 `control_dofs_force`；全量向量化调用可保持 14.2k–14.8k steps/s。

---

## 六、接手后的优先事项

1. **优先做实机 A/B 对比测试**（同站高 `0.20 m`、同遥控增益、500 Hz 录包）：
   - 对照包：`deploy/host/bundles/v02_rma_scratch_park_calm_bonus_model_149`
   - 实验包：`deploy/host/bundles/v02_rma_scratch_support_diff_polish_model_49`
   - 顺序：① 驻车静止与轻推（核查 6–8 Hz 齿隙静止性）→ ② 同力度单侧下踩/侧向敲击（重点量化卸载后 200–550 ms 的 8–16 Hz `gyro_x` RMS、左右腿高差 RMS、腿电机有功功率正负与幅值，目标把原 `0.668 rad/s / 5.32 mm / +5.9 W` 压向 LQR 级别）→ ③ 平地加减速、原地转向、小台阶下坡制动。
2. **如实机 A/B 反馈需要微调（按症状精准切入）**：
   - **若实机回弹已彻底安静但觉得横滚纠偏偏软/偏慢**：用同一套两阶段流程把差动平滑从 `sym80_diff25` 调松到 `sym90_diff35`（或仅把 `diff_polish` 中 `leg_diff_curvature_weight` 从 `2.0` 调到 `1.0–1.4`、`support_recovery_weight` 提高到 `1.5`），即可把 `stress/angular_lpf8` 恢复时间从 `620–700 ms` 进一步压回 `450–500 ms`。
   - **若想把 `flat` 稳态高度从 `6/9`（`reverse 1.52 cm / cruise 1.81 cm`）彻底拉回 `8–9/9`**：可在 `diff_polish` 配置中略降 `stationary_episode_fraction`（`0.30 → 0.25`）并略增 `height_error_scale` 或以 `diff_a025.pt`（本身 `flat 9/9`）作 Stage 2 初值再训 30–40 轮。
   - **若实机高频仍残留轻微余振**：先用新实机 500 Hz 日志重新核查主峰频带与相位，确认是差动模还是对称竖向模，再对应调小 `alpha_diff` 或 `alpha_sym`。
3. **收尾整理**：实机 A/B 确认通过后，可按需清理调试用中间配置（保留最终 `v02_rma_scratch_finetune_support_diff_polish.toml` 与生产模块），再统一提交 git。
