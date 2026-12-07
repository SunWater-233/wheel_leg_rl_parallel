# RMA 从头训练（本机 RTX 4060 Laptop）进度与交接文档

> 历史记录。本文中的训练配置命令对应 Git 提交 `dccc96f`。当前入口见 [训练配置索引](../../../training/configs/README.md)。

> 最后更新时间：2026-12-02 18:39（UTC+8）
> 仓库：`E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel`（分支 `feature/rma`）
> 运行根目录：`E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training\outputs\rma_scratch_local_20261202`

---

## 1. 当前总览（供其他 AI 快速接手）

| 阶段 | 输出目录 | 配置 | 并行 × 轮数 | 状态 | 核心结果 |
| --- | --- | --- | --- | --- | --- |
| Stage 1 (v1，已弃用) | `teacher_flat/` | 原版 `v02_rma_scratch_teacher_flat.toml` | 4096 × 541（手动中止） | 已归档 | 诊断出“站桩局部最优”（`±0.8 m/s` 指令实测 `0.00–0.03 m/s`）并修复 |
| **Stage 1 平地 Teacher (v2)** | `teacher_flat_v2/` | 修正版 `configs/v02_rma_scratch_teacher_flat.toml` | **4096 × 800** (78.6M 步) | **已完成并通过验收** | `rew=163.9`, `fall=0.000`, 9/9 标称平地跟踪全过（`±2.8 rad/s` 实测 `+2.765/-2.768`） |
| **Stage 2A 地形 Teacher** | `teacher_terrain/` | `configs/v02_rma_scratch_teacher_terrain.toml` | **4096 × 800** (78.6M 步) | **已完成，门禁未完全过关** | 驻车俯仰极稳（`0.012 mrad/s`），标称粗糙坡倒车 `8/8 (max 4.8cm)`；但 `stairs` 超时多、`bars` `0/16` |
| **Stage 2B 地形强化（进行中）** | `teacher_terrain_p2/` | `configs/v02_rma_scratch_teacher_terrain_p2.toml` | **4096 × 800** (78.6M 步) | **后台训练中（~286/800，ETA ~2h）** | 第 150 轮奖励已达 `115.8`，`std` 降至 `0.13`，`rma_latent_mae` 低于常量基准 ~38–41% |
| Stage 2B 门禁复测 | `eval_teacher_gate_p2/`（待建） | — | — | 待 Stage 2B 完成后执行 | 复测驻车、20 ms 回转、标称 & 配对 DR 双种子复杂地形 |
| Stage 3 Student 蒸馏 | `student/`（待建） | `configs/v02_rma_scratch_student.toml` | `4096 × 200`（约 30–40 min） | 待门禁通过后执行 | 冻结 Actor，用 25 帧历史蒸馏 4D RMA latent |
| 最终配对验收 & 导出 | `eval_student_vs_v3/` & `bundles/` | — | — | 待执行 | 同物理域对比 `v3 (model_99)` + 48 域固定潜变量消融 + NumPy 导出 |

---

## 2. 本机运行环境与 GPU 满血要点

- **GPU**：NVIDIA RTX 4060 Laptop GPU（8188 MiB VRAM，110 W 上限）。
- **关键吞吐发现**：在 `1024–3072 envs` 时 GPU 睿频卡在 `780–795 MHz`（功耗仅 14–19 W，吞吐 2.5k–3.6k steps/s）；拉到 **`4096 envs`** 后触发满血睿频 **`2520–2535 MHz`**（功耗 40–79 W，显存仅占 2.7–3.6 GB），吞吐飙升至 **平地 9.5k–10.3k steps/s / 地形 7.1k–8.2k steps/s**。
- **Windows Python 环境注意事项**：
  本机 shell 直接调用 `training\.venv\Scripts\python.exe` 或 `uv run` 会报 `ImportError: DLL load failed while importing _ctypes`。**必须使用底层 CPython + 显式 `PYTHONPATH`**：
  ```powershell
  $py = "C:\Users\SunWater\AppData\Roaming\uv\python\cpython-3.12.11-windows-x86_64-none\python.exe"
  $repo = "E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training"
  $env:PYTHONPATH = "$repo\.venv\Lib\site-packages;$repo"
  ```
- **日志编码说明**：PowerShell `*>` 重定向的 `.log` 文件为 **UTF-16LE** 且含 ANSI 颜色码，用 Python 读取时请按 UTF-16 解码（或直接用下方命令）。

---

## 3. 如何查看当前后台训练进度（即拷即用）

### 3.1 检查后台训练进程与 GPU 状态
```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,clocks.gr,temperature.gpu --format=csv
Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.WorkingSet64 -gt 500MB } | Select-Object Id,CPU,@{n='RAM_GB';e={[math]::Round($_.WorkingSet64/1GB,2)}},StartTime
```

### 3.2 查看 Stage 2B 最新训练曲线（每 25 轮 + 最新一轮）
```powershell
& "C:\Users\SunWater\AppData\Roaming\uv\python\cpython-3.12.11-windows-x86_64-none\python.exe" `
  "C:\Users\SunWater\.gemini\antigravity\brain\78846d8a-6dde-47d3-ac98-9593fc836b3b\scratch\parse_train_log.py" `
  "E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training\outputs\rma_scratch_local_20261202\teacher_terrain_p2.log" 25
```

### 3.3 直接查看日志末尾或已保存的 Checkpoint
```powershell
Get-Content "E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training\outputs\rma_scratch_local_20261202\teacher_terrain_p2.log" -Tail 45
Get-ChildItem "E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training\outputs\rma_scratch_local_20261202\teacher_terrain_p2\model_*.pt" | Sort-Object LastWriteTime | Select-Object Name,LastWriteTime
```
- `save_interval = 50`，最终 checkpoint 为 `teacher_terrain_p2\model_799.pt`。
- 当日志最后出现 `PPO completed 800 iterations.` 且 `model_799.pt` 生成，即表示 Stage 2B 训练完成。

### 3.4 查看 TensorBoard 曲线（含课程等级 `Curriculum/maxed_fraction`）
```powershell
$py = "C:\Users\SunWater\AppData\Roaming\uv\python\cpython-3.12.11-windows-x86_64-none\python.exe"
$env:PYTHONPATH = "E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training\.venv\Lib\site-packages"
& $py -c "
import glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ev = sorted(glob.glob(r'E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training\outputs\rma_scratch_local_20261202\teacher_terrain_p2\events.out.*'))[-1]
ea = EventAccumulator(ev); ea.Reload()
for tag in ('Train/mean_reward','Curriculum/maxed_fraction','Curriculum/mean_terrain_level','Episode/terrain_progress_m','Episode/fall_rate','Episode/pitch_abs_deg','Policy/mean_noise_std','Loss/rma_latent_mae','Loss/rma_constant_latent_mae'):
    vals = ea.Scalars(tag)
    if vals: print(f'{tag:32s} step={vals[-1].step:4d} val={vals[-1].value:.4g}')
"
```

---

## 4. 已完成的改动与关键历史数据

### 4.1 工作区关键配置改动（均未提交）
1. `training/configs/v02_rma_scratch_teacher_flat.toml`：修正了冷启动站桩问题——恢复 `init_noise_std = 0.8`、`max_action_std = 0.0`、`entropy_coef = 0.004`，拓宽平地指令至 `[-2.0, 2.0]` / `[-4.5, 4.5]`，降低初始静止占比（`stationary 0.08 / rel_standing 0.10 / start_stop 0.15`）及 `park_position_weight = 0.15`，开启左右镜像对称增强 `symmetry.enabled = true`。
2. `training/configs/v02_rma_scratch_teacher_terrain_p2.toml`（新建）：继承 `v02_rma_scratch_teacher_terrain.toml`，用于 Stage 2B 强化：
   - 调整地形赛道配比：`bars=0.18`（`variant_weights=[0.20, 0.35, 0.45]`）、`compound=0.14`、`single_side=0.04`、`speed_bump=0.04`，将 `stairs / inv_stairs_high / rough / slope / inv_slope` 的合计占比从 `0.10` 翻倍至 **`0.20`**；
   - 收紧探索噪声与学习率：`max_action_std = 0.14`、`entropy_coef = 0.001`、`lr = 5e-5`、`desired_kl = 0.008`、`clip_param = 0.15`；
   - 强化驱动/回转跟踪权重：`forward_reward_weight = 3.2`、`yaw_reward_weight = 2.4`，平地驻车占比微调为 `stationary = 0.18 / start_stop = 0.20`。

### 4.2 Stage 1 平地 Teacher (`teacher_flat_v2/model_799.pt`) 标称验收结果
- 全部 **9/9** 工况零跌倒通过：
  - 静止 `0.20 m`：`vx=-0.001 m/s`, `wz=0.000`, `pitch=0.11°`, `roll=0.01°`
  - 正反向 `±0.8 m/s`（`0.22 m` 与 `0.18 m`）：`±0.73–0.76 m/s`, `pitch ≤ 0.10°`
  - 高速 `±1.8 m/s`：`+1.705 / -1.631 m/s`, `pitch ≤ 0.71°`
  - 双向回转 `±2.8 rad/s`：**`+2.765 / -2.768 rad/s`**（高度对称，误差 `0.03 rad/s`）

### 4.3 Stage 2A 地形 Teacher (`teacher_terrain/model_799.pt`) 门禁评测 vs `v3 (model_99.pt)`
完整原始 CSV 位于 `outputs/rma_scratch_local_20261202/eval_teacher_gate/`：

| 指标 | v3 (`model_99`) | Scratch Teacher 2A (`model_799`) |
| --- | --- | --- |
| 标称驻车 30 s 漂移 / 静止俯仰 RMS | `+20.43 mm` / `1.036 mrad/s` | `-19.71 mm` / **`0.012 mrad/s`** |
| 上限延迟驻车 静止俯仰 / 推后 6–8 Hz | `2.147` / `15.38 mrad/s` | **`0.039`** / **`7.57 mrad/s`** |
| 20 ms 回转 MAE (`±2.8`) / 10–25 Hz 抖动 | `0.0186 (0.0302)` / `1.64 mrad/s` | `0.0868 (0.0657)` / **`0.81 mrad/s`** |
| 标称复杂地形（2 种子 128 项） | `106/128`（fall=12, left=9, to=1） | `83/128`（fall=16, left=7, **to=22**） |
| 标称 `rough_slope` 倒车（8 项） | `8/8`，均值 `3.0 cm` / 最大 `7.9 cm` | **`8/8`**，均值 `3.9 cm` / **最大 `4.8 cm`** |
| 配对 DR 复杂地形（2 种子 128 项） | `91/128`（fall=18, left=9, to=10） | `67/128`（fall=22, left=8, **to=31**） |
| 配对 DR `rough_slope` 倒车（8 项） | `7/8`，全项均值 `19.6 cm` / 最大 `34.9 cm` | `6/8`（1 fall），均值 `32.2 cm` / 最大 `67.0 cm` |
| `bars` 全项（标称 / 配对 DR） | `4/16` / `5/16` | `0/16` / `0/16` |

---

## 5. Stage 2B 跑完后的后续执行步骤

### Step 1：复测 Stage 2B Teacher 门禁（对比 `v3 model_99`）
```powershell
$py = "C:\Users\SunWater\AppData\Roaming\uv\python\cpython-3.12.11-windows-x86_64-none\python.exe"
$repo = "E:\ProjectGarage\RoboMater\RL\wheel_leg_rl_parallel\training"
$scratch = "C:\Users\SunWater\.gemini\antigravity\brain\78846d8a-6dde-47d3-ac98-9593fc836b3b\scratch"
$env:PYTHONPATH = "$repo\.venv\Lib\site-packages;$repo"
Set-Location $repo

$v3 = "$repo\outputs\rma_v3_terrain_local_20261201\finetune\model_99.pt"
$t2b = "$repo\outputs\rma_scratch_local_20261202\teacher_terrain_p2\model_799.pt"
$evalDir = "$repo\outputs\rma_scratch_local_20261202\eval_teacher_gate_p2"
New-Item -ItemType Directory -Force -Path $evalDir | Out-Null

& $py -m eval.parking_stability $v3 $t2b --timing-profile nominal --output "$evalDir\parking_nominal.csv"
& $py -m eval.parking_stability $v3 $t2b --timing-profile upper   --output "$evalDir\parking_upper.csv"
& $py -m eval.yaw_stability     $v3 $t2b --timing-profile hw20ms  --output "$evalDir\yaw_hw20ms.csv"
& $py "$scratch\eval_complex_det.py"       $v3 $t2b --output "$evalDir\complex_det_2seeds.csv"
& $py "$scratch\eval_complex_paired_dr.py" $v3 $t2b --output "$evalDir\complex_paired_dr_2seeds.csv"
& $py "$scratch\analyze_eval_suite.py" $evalDir
```

### Step 2：Stage 3 Student 蒸馏（确认 Teacher 门禁达标后）
> 注意：`v02_rma_scratch_student.toml` 当前继承 `v02_rma_scratch_teacher_terrain.toml`，如需按 Stage 2B 赛道分布蒸馏，可临时保持或改为继承 `v02_rma_scratch_teacher_terrain_p2.toml`（保持 `rma_mode = "student"`、`lr = 3e-4`、`schedule = "fixed"`）。
```powershell
& $py main.py train `
    --config configs/v02_rma_scratch_student.toml `
    --init-checkpoint outputs/rma_scratch_local_20261202/teacher_terrain_p2/model_799.pt `
    --num-envs 4096 `
    --iterations 200 `
    --output outputs/rma_scratch_local_20261202/student *> outputs/rma_scratch_local_20261202/student.log
```

### Step 3：最终 Student 验收与固定潜变量消融 + 部署导出
1. 用与 Step 1 相同的 5 项评测对比 `Base (outputs/manager/runs/6d729eb658ec/artifacts/model_120.pt)`、`v3 (model_99.pt)` 和新 `scratch Student (student/model_199.pt)`；
2. 跑 48 域配对随机动力学 + 上限延迟**固定潜变量消融**（参考脚本 `C:\Users\SunWater\.gemini\antigravity\brain\78846d8a-6dde-47d3-ac98-9593fc836b3b\scratch\eval_rma_paired_ablation.py`），核对新 Student 的在线适配增益、30 s 静止漂移、分档回转（重点 `±2.8 rad/s`）、随机粗糙坡倒车出道率、`0.18 m` 倒车横坎跌倒率；
3. 按需决定是否跑 `v02_rma_scratch_finetune.toml` 联合微调，最后导出 NumPy 部署包并核对 PyTorch/NumPy 一致性误差：
   ```powershell
   & $py ..\deploy\host\export_policy.py --checkpoint outputs/rma_scratch_local_20261202/student/model_199.pt --output outputs/rma_scratch_local_20261202/bundles/scratch_student
   ```

### 关键对照模型路径
- **Base（当前实车默认）**：`training/outputs/manager/runs/6d729eb658ec/artifacts/model_120.pt`
- **RMA v2 Student**：`training/outputs/rma_v2_hjc_20261201/student/model_119.pt`
- **RMA v3 Terrain Finetune（当前主线对照）**：`training/outputs/rma_v3_terrain_local_20261201/finetune/model_99.pt`
- **历史报告**：`deploy/host/doc/rma_evaluation_report_20261201.md`、`deploy/host/doc/rma_v3_terrain_evaluation_report_20261202.md`
