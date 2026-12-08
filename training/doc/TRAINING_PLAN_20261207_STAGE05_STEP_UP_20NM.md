# V0.2 Stage 05 单级上台阶训练与部署方案（评审稿）

> **日期**：2026-12-07 · **仓库**：`wheel_leg_rl_parallel`（分支 `feature/rma`）  
> **对齐固件**：`E:\ProjectGarage\RoboMater\RL\2027_normal_wheel_legged_infantry`（Sunwater USB 协议，本轮**不修改固件与通信协议**）  
> **常态基线**：`model_49.pt`（SHA-256 `4eb6ac6b6f05e6b419ea66f2c972add3d380ab29103e650d621213046c354e0e`，冻结不动）  
> **状态**：**待评审（未修改任何训练/部署代码）**

---

## 1. 核心目标与已拍板设计原则

本方案面向 **Stage 05 单级上台阶**，目标是在**完全保护已实机验证的常态策略 `model_49` 零退化**的前提下，独立训练一个可部署的上阶 policy，并解决 12 月 7 日实机测试暴露的单侧卡阶、力矩截断与翻车问题。

以下 4 条为本轮已确定的硬约束：

1. **双路径隔离，常态冻结**：`model_49` 的网络权重、RMA、驻车、指令调理与 `±0.35 rad` 解码原样保留；仅新增并训练独立上阶 policy。
2. **训练与评测扭矩上限对齐实机 `20.0 N·m`**：真实固件 [robot_param.h](file:///E:/ProjectGarage/RoboMater/RL/2027_normal_wheel_legged_infantry/chassis/Application/Config/Inc/robot_param.h#L131) 与 [rl_ctrl_chassis_sunwater.c](file:///E:/ProjectGarage/RoboMater/RL/2027_normal_wheel_legged_infantry/chassis/Application/RL_Ctrl/Src/rl_ctrl_chassis_sunwater.c#L140-L154) 将腿关节 500 Hz PD 输出硬限幅在 **`±20.0 N·m`**（轮电机 `±5.0 N·m`）。Stage 05 训练、评测及 Host 诊断全部改为 `20.0 N·m`。
3. **无独立显式上阶入口，腿长拉高即上台阶模式**：沿用固件现有遥控映射（[rl_ctrl_chassis_sunwater.c](file:///E:/ProjectGarage/RoboMater/RL/2027_normal_wheel_legged_infantry/chassis/Application/RL_Ctrl/Src/rl_ctrl_chassis_sunwater.c#L91-L93) 中拨动 SC 时 `obs.height_set` 由 `0.20 m` 拉高至 `0.32 m`）。Host 按 `height_set` 自动路由至上阶分支，松开 SC 回到 `0.20 m` 且双轮承重回稳后平滑交回 `model_49`。
4. **策略严格遵守固件安全红线（不改固件）**：
   - 姿态保护：`|pitch| < 45°`、`|roll| < 45°`（否则固件锁存 `RL_SUNWATER_FAULT_ATTITUDE` 零力）；
   - **等效腿高正值保护**：每帧必须保证 `leg->height = L0 * cos(phi0 - π/2 + pitch) > 0`（否则固件置位 `RL_SUNWATER_FAULT_MOTOR` 并立即锁存零力）。因此上阶策略的摆腿角必须严格约束在 **`|theta| = |phi0 - π/2 + pitch| ≤ 75°`** 以内（留 `15°` 安全裕度），不允许甩过 `±90°`。

---

## 2. 实机日志诊断与关键纠偏（方案依据）

基于 `2027_normal_wheel_legged_infantry` 的精确 VMC（[leg_kinematics.c](file:///E:/ProjectGarage/RoboMater/RL/2027_normal_wheel_legged_infantry/chassis/Algorithm/Src/leg_kinematics.c)，重建误差全段最大仅 `0.011 mm`）重新解析了 12 月 7 日两份关键实机日志，得到以下必须纳入设计的实证结论：

### 2.1 对 `21:02` LQR 日志的重大纠偏
- **原交接文档中选出的 3 段“无故障段”（`44.02–44.98`、`68.05–69.15`、`113.73–114.84 s`）并非上台阶动作**：
  - 3 段入口均为平地低速/静止（`L0 ≈ 21 cm`，`vw ≈ 0 ~ -0.4 m/s`），切入后立刻缩腿到 `14.6 cm` 并向前摆到 `-55°` 再起身。
  - 根因是固件 [wheel_leg_set.c](file:///E:/ProjectGarage/RoboMater/RL/2027_normal_wheel_legged_infantry/chassis/Algorithm/Src/wheel_leg_set.c#L37-L65) 进入 `CHASSIS_IDLE` 时未清零 `stepup.stepup_status`，导致上次上阶中断后，下次在平地切 `STEPUP` 直接续跑了残留的 `STEPUP_MOVE_LEG_DOWN → STEPUP_GETUP`。**这 3 段不可用作上阶教师轨迹。**
- **真正爬台阶的是此前被排掉的 6 段（`Seg #0/2/4/6/8/10`）**：
  - 其中 **4 段（`3.79 / 35.28 / 75.53 / 122.90 s`）的 `MOTOR_OFFLINE (0x0004)` 并非真掉线**：500 Hz 上升沿全部精确落在 `theta_R = +90.1° ~ +90.7°`、`vmc_h = -0.0007 ~ -0.0035 m`，是由 `SunwaterSample` 的 `leg->height <= 0` 检查触发的假故障。
  - 这 4 段反映的本车真实入阶窗口为：高姿 `L0 = 33.8–34.6 cm`，入阶速度 `vw = 1.0–1.5 m/s`，但 LQR 将双腿后摆至 `+95° ~ +118°`（越过 `90°` 红线），因此 RL 上阶策略**不能照搬 LQR 过 `90°` 的后摆轨迹**，而必须改为“高姿接近 + 大行程主动收腿 + `|theta| ≤ 75°` 内的受控摆腿与补爬”。
  - 另外 2 段（`50.257 s` 左 `phi4` 归零、`91.814 s` 以 `2.41 m/s` 高速撞阶时右 `phi4` 瞬冲 `-24.1 N·m` 后归零）属于高冲击下的真实单电机掉力/保护，提示应限制过猛的高速撞阶与力矩尖峰。

### 2.2 对 `20:46` RL（BC v3）单侧卡阶日志的根因定位
- **`±20 N·m` 截断验证**：在 222 帧高负荷样本（`|tau_pd_exp| > 20.5 N·m`）中，原 Host `40 N·m` 模型力矩残差中位数/P95 高达 `14.39 / 21.16 N·m`；按固件 `±20 N·m` 截断后，中位数骤降至 `5.88 N·m`（全段 RMS `2.30 → 1.53 N·m`）。
- **静态硬件基本对称**：平地驻稳 1275 帧统计 `L0_L = 21.31 cm`、`L0_R = 21.29 cm`（差 `+0.02 cm`），关节角左右差 `< 0.0054 rad (0.3°)`，仅右 `phi4` 静力矩均值略高 `1.0 N·m`（`7.37` vs `6.35 N·m`）。
- **4 次单侧卡阶翻车（`101.5 / 118.5 / 142.8 / 182.3 s`）的完整失效链**：
  1. 以 `height_set = 0.32 m`（`L0 ≈ 34 cm`）、`vw ≈ 1.0–1.4 m/s` 撞阶，`pitch` 抬头到 `+15° ~ +19°`；
  2. BC v3 给出大幅收腿目标（估算 `-40 N·m`），被 MCU 在 `-20 N·m` 切顶，腿仅后摆至 `+28° ~ +38°`；
  3. **左轮先越沿缩腿**（`L0_L → 16.6–20.3 cm`，左 `phi4` 卸力至 `0 ~ +4 N·m`），**右轮卡在下层**（`L0_R ≈ 25.1–26.9 cm`，右 `phi4` 在 `-20 N·m` 满载顶死 `0.30–0.36 s`）；
  4. **直接致翻动作**：左轮上台后，BC v3 反而急于将左腿重新伸向 `33.9 cm` 追高指令，把车身顶成 `roll = +23° ~ +30.5°`（左高右低）最终倒地。
- **对应训练代码缺陷**（[stairs_task.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/tasks/stairs_task.py#L363-L516)）：原任务卡阶检测 `dz_rate` 取 `wheel_bot_z.amax(dim=1)`（较高轮），收腿/抬轮奖励取双轮均值，导致一侧先上后掩盖另一侧卡死；且旧 `allow_body_slide` 鼓励 360° 过顶翻腿，与固件 `height > 0` 红线直接冲突。

### 2.3 仿真模型与真实固件物理参数核对

| 参数项 | 真实固件（`2027_normal_wheel_legged_infantry`） | 现有 V0.2 仿真 / Host 配置 | 本轮处理 |
| --- | --- | --- | --- |
| 整机总质量 | `19.848 kg`（`BODY_M=16.233 kg`） | `20.466 kg`（`wheel_leg_ground.xml`，差 `+3.1%`） | 保持现有 XML，域随机化 `body_mass_scale=[0.82, 1.25]` 已完整覆盖 |
| 气弹簧力 | 单边 `200 N`（`SPRING_ENABLE=1`） | 单边 `200 N`（`gas_slide_L/R`） | 一致，保留域随机化 |
| 连杆/轮尺寸 | `L1=0.21, L2=0.25, R=0.058, track=0.4373 m` | 完全一致 | 一致 |
| 轮电机力矩限幅 | `±5.0 N·m` | `±5.0 N·m` | 一致 |
| **腿关节力矩限幅** | **`±20.0 N·m`（`JOINT_TORQUE_MAX`）** | **`±40.0 N·m`（严重偏大 2 倍）** | **Stage 05 训练、评测与 `joint_calibration.json` 统一改为 `20.0 N·m`** |
| **固件安全红线** | `|pitch|,|roll| < 45°` 且 **`leg->height > 0`** | 仿真未惩罚 `|theta| → 90°` | **纳入上阶动作限幅、惩罚与硬评测指标** |
| 上阶入口信号 | 遥控 SC 使 `obs.height_set: 0.20 → 0.32 m`；RL 不被收回 | Host 尚无双策略分流 | **Host 按 `height_set` 自动切换分支** |

---

## 3. 双分支部署架构与“拉高即上阶”切换契约

### 3.1 Host 路由与状态机

Host 在现有 50 Hz 控制循环（[policy_runtime.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/deploy/host/policy_runtime.py)）外包一层双策略调度器，**不修改 MCU 固件及 142/140 字节 USB 协议**：

```mermaid
flowchart LR
    N["NORMAL 常态分支\nmodel_49 冻结 (±0.35 rad)"]
    S["STEP_UP 上阶分支\n新策略 (20 N·m, 分关节限幅)"]
    T["EXIT_TRANSITION 平滑过渡\n压稳姿态并回归常态包络"]

    N -->|"height_set >= 0.28 m\n(连续 2 帧防抖)"| S
    S -->|"height_set <= 0.24 m\n且双轮平稳/低角速/姿态回正\n或安全退出已停稳"| T
    T -->|"姿态落入 model_49 接管包络\n(持续 >= 0.20 s)"| N
    S -->|"异常/超时/挂阶\n(保持在分支内执行卸力/退回)"| S
```

### 3.2 关键切换细节（对齐复旦多策略切入/切出实践）
1. **零回归硬保障**：当全程 `height_set < 0.28 m`（未触发上阶）时，直接透传至原 `WheelLegPolicyController(model_49)`，离线回放 `20:37` 与 `ember_log_12_6` 要求 `q_ref / v_ref / kp / kd` **逐帧 0 误差**。
2. **切入（`NORMAL → STEP_UP`）**：
   - 触发条件：`obs.height_set >= 0.28 m` 连续满足 2 帧（40 ms 防抖）；
   - 状态初始化：从当前实测状态与当前高度生成首个参考目标，**按上阶分支自身动作缩放与归一化口径**重建上阶分支的观测历史缓冲与 `last_actions`（用当前实测关节角反推等效初始 `last_actions`，避免切入第一拍跳变）。
   - 训练环境须从相同的常态接近态（`h ≈ 0.20 m` 拉高至 `0.32 m` 的动态过程及已达高姿的接近态混合）起步，消除切入分布偏移。
3. **切回（`STEP_UP → EXIT_TRANSITION → NORMAL`）**：
   - 触发条件：操作手松开 SC（`obs.height_set <= 0.24 m`）；
   - **禁止高姿/大摆角硬切**：若此时仍处于单侧悬空、大摆角或高横滚，继续由上阶分支完成落轮承重或安全退回并把目标腿高平滑回落至 `0.20 m` 附近；
   - 仅当连续 `≥ 0.20 s` 满足 `|pitch| ≤ 10°`、`|roll| ≤ 8°`、`|wx|,|wy| ≤ 1.0 rad/s`、双腿关节偏差落入 `model_49` 可控包络（如相对名义 `±0.25 rad` 内）且 `leg_height` 左右差 `≤ 3 cm` 时，重建 `model_49` 的历史缓冲、RMA 历史与驻车上下文，交回 `model_49`；
   - 固件级安全仲裁（姿态 `45°`、超时、电机在线）全程持续生效。

### 3.3 观测与网络结构契约
- **方案 A（推荐首轮默认：沿用现有 28D×5 + 25 帧 RMA 契约）**：
  - 优点：可直接从 `model_49.pt` 完整热启动（actor + RMA student + learned parking 全部无损继承），导出工具 [export_policy.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/deploy/host/export_policy.py) 与现有对称性镜像逻辑可直接复用；通过 5 帧历史关节位置误差 `q_sim - q_nom`、角速度与 25 帧 RMA 历史即可隐式感知 `20 N·m` 饱和与单侧堵转；
  - Critic 侧保留特权信息：左右轮真实垂向/水平接触力、左右轮相对台阶前沿的 `(dx, dz)`、当前接触阶段 one-hot、台阶高度与摩擦系数。
- **方案 B（备选增强：上阶分支 Actor 额外增加 6D 电机反馈力矩归一化输入）**：
  - `RL_SunwaterObservation_t` 已有实测 6 轴反馈力矩 `motors[i].torque`，实机零新增通信开销；若首轮方案 A 在单侧卡阶辨识速度上不足，可在上阶分支输入层扩展这 6 维（仅影响上阶 bundle，不影响 `model_49`）。

---

## 4. 动作解码、行程约束与 `20 N·m` 落点

### 4.1 上阶分支专用解码（训练 / 评测 / 导出 / Host 四端共用）
- **为什么既不用 `±0.35 rad` 也不用全局 `±3.50 rad`**：
  - 常态 `±0.35 rad` 在高姿 `0.32 m` 下无法把腿充分收短至 `15–17 cm` 并向后摆过台阶沿；
  - 全局 `±3.50 rad`（BC v3）会破坏精细控制并极易越过固件 `|theta| = 90°` 红线。
- **本轮解码契约**：
  - 以当前指令高度 `cmd_height` 对应的名义关节角 `q_nom(cmd_height)` 为基准，采用**按关节独立限幅 + 步长变化率限幅 + VMC `|theta|` 安全守护**：
    1. 初步建议上阶腿动作缩放 `leg_action_scale = 0.35`（低于 BC v3 的 `0.50`，保留精细度），并经闭链运动学扫描干涉与净空后定出**分关节偏移上限**（例如 `hip` / `hipknee` 分别按实车无干涉与 `|swing| ≤ 65°` 包络定界，大致在 `±0.9 ~ ±1.4 rad` 量级，而非 `±3.5 rad`）；
    2. 增加每拍最大关节目标变化率限幅 `|Δq_target| ≤ dq_max * dt`（防止一步大跳变在 `20 N·m` 下拉出无意义饱和死区）；
    3. **软件级 `|theta|` 红线守护**：解码前/后通过 V0.2 闭链正运动学检查目标姿态的机身摆角 `swing = phi0(q_target) - π/2`，结合当前 `pitch` 保证目标对应的 `|swing + pitch| ≤ 75°`（低于固件 `90°` 断电阈值留出 `15°` 动态超调余量）。
  - 以上解码逻辑抽成单一共享模块，训练环境、评测脚本与 `deploy/host` 严格调用同一公式并加单元测试校验一致。

### 4.2 `20 N·m` 扭矩上限的配置落点
- **新增 Stage 05 专用训练配置**（如 `training/configs/stage_05_step_up_20nm.toml`）：显式设 `leg_torque_limit = 20.0`，保留 `wheel_torque_limit = 5.0`、50 Hz 策略 / 500 Hz `LegTorqueActuator`、硬件延迟范围（`leg_target_delay_steps=[4,14]`、`wheel_target_delay_steps_range=[8,18]`、`imu_obs_delay_steps=[1,6]`、`leg_torque_lpf_tau_s=[0.002,0.011]`）与轮端齿隙 `wheel_backlash_deg=[0.0, 1.8]`；
- **评测脚本 [step_up.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/eval/step_up.py)**：`--hw-timing` 下同步固定 `leg_torque_limit = 20.0`（支持 `--leg-torque-limit` 参数显式覆盖，便于和历史 `40 N·m` 报告做对照）；
- **上位机诊断配置 [joint_calibration.json](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/deploy/host/configs/joint_calibration.json#L36-L39)**：`torque_limits_nm.leg` 改为 `20.0`，消除虚假的 `PD_TORQUE_MISMATCH` 误报；
- **历史复现配置 `stage_01~04`**：保持 `40.0` 不动，确保既有单元测试和历史 `model_49` 复现链路不被破坏。

---

## 5. 台阶高度、地形与课程设计（对齐华南虎 & 复旦开源）

### 5.1 开源参考高度口径核实
- **复旦开源**（[terrain.py](file:///E:/ProjectGarage/RoboMater/RL/Ref_Git/fudan_rl_wheel_leg/plane/wheel_legged_gym/utils/terrain.py#L129)、[legged_robot_config.py](file:///E:/ProjectGarage/RoboMater/RL/Ref_Git/fudan_rl_wheel_leg/plane/wheel_legged_gym/envs/base/legged_robot_config.py#L81)）：
  - 10 级难度课程（`difficulty = i / 10`），`step_height = 0.05 + 0.18 * difficulty` → **`50 ~ 212 mm`**（满难度 `230 mm`），阶宽 `0.7 m`，平台 `4.0 m`。
- **华南虎开源**（[terrains.py](file:///E:/ProjectGarage/RoboMater/RL/Ref_Git/wheeled-legged_RL/source/agent_tasks/agent_tasks/manager/mdp/isaaclab/terrains.py#L299-L337)、[terrains.py](file:///E:/ProjectGarage/RoboMater/RL/Ref_Git/wheeled-legged_RL/source/agent_tasks/agent_tasks/manager/mdp/isaaclab/terrains.py#L387-L393)、[stair.py](file:///E:/ProjectGarage/RoboMater/RL/Ref_Git/wheeled-legged_RL/source/agent_tasks/agent_tasks/direct/wheelbipe/state_machines/stair.py#L86-L87)）：
  - RM 标准台阶 `STAIR_FOR_RM / STAIR_FOR_RM1`：**`180 ~ 220 mm`**（`step_width = 1.5 m`，`platform_width = 2.0 m`）；
  - 通用/旋转台阶 `STAIR_FOR_RM_ROT` 与探测窗口：**`150 ~ 250 mm`**。

### 5.2 Stage 05 分级课程与鲁棒采样设计
结合两家开源高度范围、V0.2 拆分 CAD 碰撞体（`use_cad_split_base = true`）以及 **`20 N·m` + `|theta| ≤ 75°`** 实机物理边界，设计 4 级单级台阶课程（全程**关闭 `allow_body_slide`**，从下层平面完整接近，台阶立面前 `25 mm` 保留超低摩擦 `μ=0.02` 防止轮胎作弊爬墙）：

| 课程档位 | 台阶高度 | 入阶目标速度 | 偏航斜角（左右镜像） | 定位与说明 |
| --- | --- | --- | --- | --- |
| **L0 入门档** | `60 / 80 / 100 mm` | `0.60 ~ 1.50 m/s` | `0° ~ ±6°` | 对齐复旦入门级，先建立高姿接近、主动缩腿与双轮同步落台 |
| **L1 中级档** | `120 / 150 mm` | `0.60 ~ 1.80 m/s` | `0° ~ ±8°` | 对齐华南虎起步级，开始强化单侧先上后的落后轮补爬 |
| **L2 核心档（RM 标准）** | `180 / 200 mm` | `0.80 ~ 2.00 m/s` | `0° ~ ±10°` | **核心验收档**（复旦/华南虎共同核心目标），严格考核 `20 N·m` 下的单侧补爬与防翻 |
| **L3 高难与边界档** | `220 mm`（及 `230–250 mm` 边界探测） | `0.80 ~ 2.20 m/s` + 低速不可爬档 `0.10–0.30 m/s` | `0° ~ ±10°` | 华南虎高台上限；经实机参数仿真验证不可爬的高/低速组合归入**安全退出**训练 |

**各档位统一混入的鲁棒/边角样本**：
1. **拉高时机随机化**：覆盖“远距已拉高到 `0.32 m`”“接近中段（`-0.6 ~ -0.2 m`）才从 `0.20 m` 拉高”“中途松开 SC 回 `0.20 m` 取消”三类工况；
2. **单侧不对称与残局起步**：混入左右地面摩擦差（如一侧 `0.45`、一侧 `1.0`）、左右镜像偏角，以及一定比例的**“一轮已上沿、另一轮在下方”单侧补爬残局初始化**（精准复刻 `20:46` 场景，解决正常接近时样本稀疏问题）；
3. **严格晋级与抗遗忘机制**（借鉴复旦升降档）：每档必须**左偏、正对、右偏三组分别达标**（均要求双轮上层承重回稳）才晋升下一档，高档达标后持续保留 `30%` 旧档采样防遗忘；全程开启左右镜像对称数据增强与 mirror loss。

---

## 6. 逐轮接触 5 状态机与落后轮优先奖励设计

针对 `20:46` 日志根因与旧 `stairs_task.py` 的均值遮蔽缺陷，新建独立于旧下阶逻辑的 Stage 05 状态机与奖励：

### 6.1 逐轮接触 5 状态定义（仿真标签与奖励驱动）
单轮状态判定：`on_upper_i = (wheel_x_i >= -0.02) & (wheel_bot_z_i >= h_step - 0.015) & (F_z_i > 5 N)`，`on_lower_i = (wheel_x_i < -0.04) & (wheel_bot_z_i <= 0.025) & (F_z_i > 5 N)`。

| 状态 | 判定条件 | 期望控制行为 |
| --- | --- | --- |
| `0: BOTH_LOWER` | 双轮均未上沿，未触发卡阶 | 高姿稳定接近，触沿前/触沿瞬间主动收腿获净空、适度摆腿（`|theta| ≤ 75°`） |
| `1: LEFT_FIRST_UPPER` | 左轮已上沿承重，右轮仍在下方 | **左腿维持低/中姿稳住支撑（禁止盲目伸回 `0.32 m`）、限制继续前顶**；右腿独立缩腿获净空、摆过台阶沿 |
| `2: RIGHT_FIRST_UPPER` | 右轮已上沿承重，左轮仍在下方 | 与状态 1 严格左右镜像 |
| `3: BOTH_UPPER` | 双轮均已上沿承重 | 车身清边（`pos_x >= 0.30 m`）、展腿回稳（`|pitch| ≤ 10°`, `|roll| ≤ 8°`）并平滑衔接降高回稳 |
| `4: STALL_EXIT` | 低速档或单/双侧卡阶超时（按**落后轮**无进展计时）或中途取消 | 停止顶墙与轮空转，卸载 `20 N·m` 饱和力矩，原地平衡或受控退回下层平面 |

### 6.2 奖励重构要点（消除均值遮蔽与 `20:46` 翻车）
1. **卡阶检测改盯落后轮**：进度判断不再看 `wheel_bot_z.amax`，而是以**两轮中较低/落后一侧**的 `(x, z)` 进展为准，彻底堵死“一侧上台掩盖另一侧卡死”的漏洞。
2. **单侧上沿后进度奖励切给落后轮**：
   - 进入 `LEFT_FIRST_UPPER / RIGHT_FIRST_UPPER` 后，推进与抬升势能奖励**仅计算落后轮**的越沿位移 `dx_lag`、相对台阶顶面净空 `z_lag - h_step` 与上沿承重达成奖励；
   - **支撑侧防顶翻约束**：严惩已上沿支撑侧在落后轮未上台前继续猛伸腿（惩罚 `L0_lead - L0_target_support` 与 `|roll|` 增长率），以及限制整体继续高速顶墙，直接对症消除 `20:46` 中 `L0_L → 33.9 cm, roll → +30°` 的失效模式。
3. **固件红线与 `20 N·m` 饱和惩罚**：
   - **摆角红线软墙**：`|theta| > 65°` 开始递增惩罚，`|theta| > 78°` 强惩罚，`|theta| ≥ 85°`（或 `leg_height ≤ 0.02 m`）直接判失败终止，确保策略绝不逼近固件 `90°` 断电线；
   - **持续饱和与顶墙惩罚**：对单侧腿关节连续处于 `≥ 19 N·m` 且无角速度/无进展的“硬顶饱和”施加时间累积惩罚，倒逼策略学会靠**缩腿找净空 + 借惯性/摆角**越沿，而非 `20 N·m` 蛮力顶墙；
   - **前后板硬撞惩罚**：延续拆分 CAD 前/后板碰撞冲量惩罚，保护前部下探交互模块。
4. **可爬档 vs 安全退出防套利**：仅在不可爬低速档、超高边界档或中途取消指令时开放 `STALL_EXIT` 正奖励；可爬档卡阶给负分，防止策略“摆烂退回”套利。

---

## 7. 实施步骤、评测扩展与验收门禁

### 7.1 分步实施顺序

| 阶段 | 核心工作 | 阶段产出与验收点 |
| --- | --- | --- |
| **Step 0：基线冻结与脚手架** | 核验 `model_49` SHA；更新 `joint_calibration.json` 扭矩上限为 `20 N·m`；跑 `model_49` 在 `20 N·m` 下的 `step_up` 与全套常态基线；搭好 Host 按 `height_set` 路由的双策略框架（先占位）。 | 基线 CSV 归档；`20:37` / `ember_log_12_6` 离线回放确认上阶关闭时输出 **0 误差**。 |
| **Step 1：运动学边界与 `20 N·m` 物理校验** | 扫描 V0.2 闭链几何干涉与 `|theta| ≤ 75°` 可达包络，定出分关节/分阶段限幅；在 `20 N·m` + 硬件延迟仿真中做高姿收腿越沿可行性预检（核实 `100 / 150 / 200 / 220 mm` 在 `20 N·m` 下的物理可达边界），并用 `20:46` 实测轨迹校验力矩饱和与滞后一致性。 | 闭链无干涉限幅表；`20 N·m` 物理可达高度边界报告（明确哪些高度属于可爬档、哪些归入安全退出档）。 |
| **Step 2：Stage 05 任务、共享解码与评测重构** | 实现四端共用的上阶动作解码模块；新建 Stage 05 逐轮 5 状态机与落后轮优先奖励；扩展 [step_up.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/eval/step_up.py)（关闭 `allow_body_slide`，拆分正对/左先上/右先上/卡阶退出分组并新增专项指标）；补齐单元测试。 | 单元测试全部通过；新 `step_up.py` 跑通 `model_49` 在 `20 N·m` 下的分组基线。 |
| **Step 3：热启动训练与课程扩课** | 从 `model_49.pt` 初始化独立上阶 policy；先在 L0/L1 档训通高姿收摆腿与单侧残局补爬（如需要可先加简化的物理可行收腿参考引导，先宽后紧），再按 `L0 → L1 → L2 → L3` 扩课至华南虎/复旦目标高度，全程 `20 N·m` + 500 Hz PD + 硬件延迟 + 齿隙 + 镜像对称。 | 留出固定种子评测达标，生成候选 checkpoint 与 `stage_05_step_up_20nm.toml`。 |
| **Step 4：Host 切换联调、配对回归与实车准备** | 导出上阶 bundle，实装 `NORMAL ↔ STEP_UP ↔ EXIT_TRANSITION` 完整切换逻辑；验证 PyTorch vs NumPy 导出一致性；跑全套配对回归（上阶专项 + 常态全套 + 拉高/松杆切换专项）；输出吊装与同车 A/B 实测清单。 | 全部仿真门禁通过；常态 0 退化；实机吊装与实地 A/B 测试就绪。 |

### 7.2 评测扩展与验收门槛
在 [step_up.py](file:///E:/ProjectGarage/RoboMater/RL/wheel_leg_rl_parallel/training/eval/step_up.py) 中强制关闭 `allow_body_slide`，固定留出种子，按 **台阶高度 × 入阶速度 × 左偏/正对/右偏** 成对评测，输出以下指标并满足门槛：

| 验收维度 | 指标要求 |
| --- | --- |
| **可爬档成功率** | 留出仿真各可爬高度档（重点 `100 / 150 / 180 / 200 mm` 及经 Step 1 确认可爬的 `220 mm`）成功率 **`≥ 90%`**；成功须满足双轮上层承重、机身清边（`x ≥ 0.30 m`）并直立回稳 `≥ 0.5 s`。 |
| **单侧补爬与对称性** | 单列左先上、右先上分组的**落后轮补爬成功率**、两轮承重时间差、单侧 `20 N·m` 饱和持续时间；左右镜像工况成功率与峰值 roll 无系统性偏置。 |
| **不可爬档安全退出** | 低速不可爬档及超物理极限档安全退出率 **`≥ 95%`**，无持续顶墙、无倒地。 |
| **固件红线硬指标（一票否决）** | 全程 `min(leg_height_vmc) > 0.03 m`（对应 `max|theta| ≤ 80°`，**0 次触碰固件 `90°` 断电线**）；`max|pitch| < 35°`、`max|roll| < 30°`（远离固件 `45°` 保护）。 |
| **常态回归与切换（一票否决）** | 未拉高时 Host 输出与 `model_49` 逐帧 **0 误差**；拉高后中途松杆取消、爬完切回 `model_49` 无抖动/无失稳；既有驻车 pitch、平地起停与变高、转向、下阶制动、横滚冲击、起身与复杂地形回归 **0 退化**。 |
| **实机验证** | 先吊装验拉高/松杆切换与限幅，再同车同角度、反方向入阶验左右对称性，全程记录 500 Hz 遥测、切入/切出标志与同步侧拍。 |

---

## 8. 待评审确认清单

请评审时重点确认以下 5 项，确认无异议后即可按 Step 0–4 落地实施：

1. **`|theta| ≤ 75°` 安全裕度是否合适**：相对固件 `90°` 断电线留 `15°` 裕度；若 Step 1 运动学/动力学预检发现 `200–220 mm` 在 `20 N·m + |theta| ≤ 75°` 下确实逼近物理极限，是否接受把 `220 mm` 划为“尽力而为 / 不可爬则安全退出”或届时再讨论是否小改固件 `leg->height <= 0` 的判断？
2. **上阶分支 Actor 观测契约选型**：首轮优先选 **方案 A（沿用 28D×5 + 25 帧 RMA，从 `model_49` 完整热启动）**，还是直接采用 **方案 B（上阶分支额外拼入 6D 电机反馈力矩）**？
3. **“腿长拉高”切换阈值**：当前固件常态固定 `0.20 m`、SC 拉高固定 `0.32 m`，Host 设 `>= 0.28 m` 切入、`<= 0.24 m` 触发退出过渡是否合适？（注：若未来遥控器加了常态连续调高到 `0.30 m`，届时需评估是否改用 `rl_flags` 独立 bit 区分。）
4. **历史配置保护**：`stage_01~04` TOML 保持 `40.0 N·m` 仅作历史快照复现，`20.0 N·m` 统一落在 Stage 05 新配置、`step_up` 评测与 `joint_calibration.json`，是否符合仓库维护口径？
5. **参考轨迹预热方式**：因 `21:02` 真实 LQR 上阶全部甩过了 `90°`，Step 3 建议直接从 `model_49` 热启动 + 课程化 PPO（必要时在 L0/L1 叠加 `|theta| ≤ 75°` 内合成的收腿运动学引导项），不再强模仿越过 `90°` 的 LQR 关节角，是否同意？

---

## 9. 评审补充（2026-12-07）

Step 0 的基线冻结和 Step 1 的可行性预检可以启动。Step 3 正式训练前，先明确切换、实际安全边界和配对评测的实现与验收口径。Step 2 验证训练和评测所需的解码与指标，Step 4 验证 Host 的完整切换。实施时以本节补充的触发条件、校验口径和验收要求为准。

### 9.1 SC 切换与 RL 控制权（补充 §1、§3、§5）

- SA 维持 RL 档时，SC 从下档拨到中档会翻转一次 `stepup_flag`。拨回下档用于准备下一次翻转，`height_set` 继续随已锁存的请求保持。切入和操作手取消均用一次“下档 → 中档”，训练中的取消样本也按此请求语义生成。 [云台遥控映射](../../../2027_normal_wheel_legged_infantry/gimbal/Application/Tasks/Src/remote_task.c#L207)
- Host 使用 `>= 0.28 m` 切入、`<= 0.24 m` 识别取消。切入防抖须收到两个不同序号的新鲜观测，两帧均须满足 RL 使能信号有效且无故障。固件失去控制权时也可能回报 `0.20 m`，因此先判断时效、`rl_flags` 和 `fault_flags`，再解释高度字段。失权或故障时走现有安全仲裁并清除上阶状态，下次接管重新判断请求。 [高度上报与故障仲裁](../../../2027_normal_wheel_legged_infantry/chassis/Application/RL_Ctrl/Src/rl_ctrl_chassis_sunwater.c#L88)
- 测试序列覆盖正常切入、上阶中途再次拨动取消、爬完但请求仍保持、解除请求后回常态，以及丢包、故障、失权后重新接管。成功后请求仍有效时保持回稳，收到有效取消且满足交接条件后再切回 `model_49`。

### 9.2 双轮承重与策略交接（补充 §3.2、§6）

- 仿真用逐轮实际接触标签判定承重，Host 用现有的 IMU、关节状态、左右轮速、反馈力矩和 VMC 腿高估计。交接前同时满足 §3.2 的姿态和关节包络，以及连续至少 `0.20 s` 的双轮承重回稳条件。实现时明确估计使用的信号、阈值、持续时间和置信不足时的处置，用仿真接触真值统计误切率，专项覆盖单轮悬空但左右 VMC 腿高差仍小于 `3 cm` 的场景。 [Sunwater 上行观测](../../../2027_normal_wheel_legged_infantry/chassis/Application/RL_Ctrl/Inc/rl_ctrl_comm_sunwater.h#L35)
- 切入和切回各自验证相邻输出帧的 `Δq_ref`、`Δv_ref` 和估算 `Δτ_PD`。以最近一帧实际下发的目标作为过渡起点，按各分支的解码和限速契约生成过渡输出。将历史、RMA 和驻车状态初始化纳入回放，尤其检查切回时 `reset_for_handover()` 清空历史后产生的首拍指令。 [Host 交接重置](../../deploy/host/policy_runtime.py#L419)

### 9.3 目标摆角、实际安全边界与 20 N·m 校验（补充 §4、§6.2、§7）

- `|theta_target| ≤ 75°` 用于动作解码和 Step 1 可达性预检。实际 `max|theta|` 与 `min(leg_height_vmc)` 分别记录、分别判定。按 `leg_height_vmc = L0 × cos(theta)`，`L0 = 0.34 m` 时 `leg_height_vmc = 0.03 m` 对应约 `84.9°`。§7 的 `80°` 和 `0.03 m` 应作为独立门槛。仿真按 `2 ms` 物理子步采样实际量，覆盖碰撞和目标延迟期间的峰值，明确接近边界时如何减小动作或转入受控退出。 [固件 VMC 公式](../../../2027_normal_wheel_legged_infantry/chassis/Algorithm/Src/leg_kinematics.c#L74)
- 复算 `20:46` 闭环日志，四个腿关节残差的全段 RMS 在按 `±20 N·m` 截断后由 `2.30` 降至 `1.53 N·m`。对任一关节的 `|tau_pd_exp| > 20.5 N·m` 的 `222` 帧，以每帧四个腿关节的最大绝对残差统计，P95 由 `21.16` 降至 `14.21 N·m`。Step 1 仍须核对指令、关节反馈和力矩的时间对齐，以及触沿时的滞后与冲击响应。 [20:46 控制日志](../../deploy/host/logs/20261207_204631_m49_test_unified_step/control_50hz.csv)

### 9.4 配对评测与常态基线（补充 §7）

- 现有 `step_up.py` 同批共用一套环境解码。配对评测须让 `model_49` 使用自身的 `0.20 rad/unit` 缩放和 `±0.35 rad` 偏移限幅，Stage 05 使用与部署一致的专用解码。两者使用同一份固定留出工况、初态和扰动种子。对左先上、右先上和关键速度档分别定义最小样本量与通过线，随各高度总成功率一并发布。 [评测配置](../eval/harness.py#L13) · [腿动作解码](../tasks/locomotion_env.py#L826)
- `model_49.pt` 的 SHA-256 已核验与文首一致。用 `ember_log_12_6` 作为原策略实机回放锚点。`20:37` 的实际闭环策略为 BC v3，且有 `1,588` 个闭环帧处于 `height_set = 0.32 m`。可将其观测用于扩展回放覆盖，常态逐帧判定只使用满足常态输入条件的序列，并让同一份冻结的 `model_49` 分别走旧入口和新调度器。要求 `q_ref / v_ref / kp / kd` 逐帧一致。 [旧版实机元数据](../../deploy/host/logs/ember_log_12_6/meta.json) · [20:37 元数据](../../deploy/host/logs/20261207_203723_m49_test_unified/meta.json#L119)

### 9.5 首轮实施口径（回应 §8）

- 首轮采用方案 A，沿用现有 actor、RMA student 和 learned parking 输入契约，从冻结的 `model_49` 权重初始化独立上阶策略。
- `20 N·m` 写入 Stage 05 专用训练配置、上阶专用评测及 Host 诊断。历史 Stage 01–04 配置按原快照复现。
- Step 1 在 `20 N·m`、现有固件红线及参考目标 `75°` 限幅下，预检 `100 / 150 / 180 / 200 / 220 mm`，重点确定 `180 / 200 mm` 核心档的可行工况。`220 mm` 在预检结果支持后纳入成功率门禁，超出可行包络的工况验收安全退出。
- `21:02` 的 LQR 日志用于定位入阶和失效窗口。若首轮课程需要参考动作，采用通过闭链、干涉和 `20 N·m` 动力学预检的收腿参考。
