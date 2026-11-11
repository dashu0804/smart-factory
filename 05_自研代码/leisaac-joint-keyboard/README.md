# LeIsaac 12 维关节键盘遥操（自建扩展）

> **不用 SO101 实体主手，只用键盘做关节空间遥操，产出与主手完全同构的 12 维关节动作数据**，
> 因此可以走完整的 ACT 链路：**采集 → 转 LeRobot → 训练 → 仿真推理**。
>
> 版本：v1.0 ｜ 2026-10-28 ｜ 实测环境见 §2

---

## 1. 这是什么

官方发布包提供两条遥操路线：

| 设备 | 动作空间 | 维度 | 能否推理 |
|---|---|---|---|
| `bi-so101leader`（实体主手） | 关节位置 | 12 | ✅ |
| `bi-keyboard`（官方键盘） | 笛卡尔 IK | 16 | ❌（推理链路只吃 12 维） |

**本扩展补上第三条路线**：

| 设备 | 动作空间 | 维度 | 能否推理 |
|---|---|---|---|
| **`bi-joint-keyboard`（本扩展）** | **关节位置** | **12** | **✅** |

核心能力：

- **单关节控制**：`1`–`6` 选关节，`W`/`S` 调角度
- **其余关节刚性锁死**：没选中的关节目标保持不变，PD 主动抵抗外力
- **按住连发**：按住 `W`/`S` 每 0.1 s 自动走一步，不用狂点
- **单关节复位**：`X` 把当前关节回默认角
- **不改发布包任何文件**：全部通过运行时补丁接入，删掉目录即恢复

---

## 2. 实测环境

| 项 | 版本 |
|---|---|
| 系统 | Ubuntu 22.04.5 LTS（内核 6.8） |
| 显卡 | NVIDIA RTX 5070 Ti Laptop（12 GB），驱动 580.178.04 **open** |
| Isaac Sim | 6.0.1（`~/isaac-sim-6.0.1`） |
| IsaacLab | 3.0.0 |
| LeIsaac | 0.4.0（`~/leisaac`） |
| LeRobot | 0.4.2，conda 环境 `leisaac-lerobot-sim`（Python 3.12） |

---

## 3. 安装指南

### 3.1 一键安装（推荐）

```bash
cd leisaac-joint-keyboard      # 换成实际克隆路径
bash install.sh
```

默认装到 `~/leisaac/custom_joint`；也可指定路径：

```bash
bash install.sh /home/liu/leisaac/custom_joint
```

安装脚本会：
1. 检查仓库、Isaac Sim、conda 环境路径
2. 复制 5 个文件
3. 对 Python 文件做语法检查、对 shell 做 `bash -n` 检查
4. 打印下一步命令

### 3.2 手动安装

```bash
mkdir -p ~/leisaac/custom_joint
cp bi_joint_keyboard.py joint_patch.py run_joint_teleop.py \
   ros2_chassis_teleop_joint.sh collect_joint.sh ~/leisaac/custom_joint/
chmod +x ~/leisaac/custom_joint/*.sh
python3 -m py_compile ~/leisaac/custom_joint/*.py
```

### 3.3 安装后自检（约 2 分钟，会开窗口）

```bash
bash ~/leisaac/custom_joint/ros2_chassis_teleop_joint.sh \
     --start_at shelf --enable_cameras --no_record
```

终端应出现：

```
[joint-patch] 模块重绑检查: OK
[joint-patch] 已接入设备 'bi-joint-keyboard'（12 维关节键盘，发布包文件未修改）
[bi-joint-keyboard] 12 维关节键盘已就绪：当前控制 **left** 臂，选中关节 **shoulder_pan**
```

点仿真窗口按 `B` 后，还会打印：

```
[joint-patch] ✅ 动作维度 = 12（action_manager.total_action_dim = 12）
```

**出现“动作维度 = 12”即表示安装成功。**

### 3.4 卸载

```bash
rm -rf ~/leisaac/custom_joint
```

发布包本来就没被改，删掉即完全恢复。

---

## 4. 操作指南

### 4.1 启动方式

**交互模式**（手动操作、需要按 `B`）：

```bash
bash ~/leisaac/custom_joint/ros2_chassis_teleop_joint.sh \
     --start_at shelf --enable_cameras
```

**采集模式**：用 §4.4 的 `collect_joint.sh`，它会自动设置 `JOINT_KEYBOARD_AUTO_START=1`（免按 `B`）。

### 4.2 键位表

| 键 | 作用 |
|---|---|
| `T` | 切换左 / 右臂 |
| `1` – `5` | 选关节：1=shoulder_pan 2=shoulder_lift 3=elbow_flex 4=wrist_flex 5=wrist_roll |
| `6` | 选夹爪 |
| `W` / `S` | 选中关节 **+ / −** 一个步长（**按住 = 连续**，0.1 s/步） |
| `Q` / `E` | 步长 **×2 / ÷2**（默认 **0.02**，下限 0.01，上限 0.32 rad） |
| `U` / `O` | 夹爪开 / 合（按住也可连续） |
| `X` | **当前选中关节复位到默认角度**（其它关节不动） |
| `B` / `R` / `N` | 开始控制 / 复位本集 / 保存本条 |

> 键位无冲突：仿真脚本另用 `P`（策略切换）与 `R`/`N`（录制），基础设备用 `B`/`R`/`N`。

### 4.3 典型操作：抓香蕉（右臂）

```
T                      切到右臂
6 → 按住 W 1 秒        夹爪张到最大
4 → W/S                腕俯仰调平（两指垂直朝下）
2 → S                  肩下降
3 → S                  肘配合，把夹爪送到香蕉两侧
6 → 按住 S 1 秒        闭合夹爪，停 1 秒让接触稳定
2 → 按住 W             缓慢抬升
N                      保存本条
```

**技巧**
- 采集时把步长降到 **0.02–0.04**（按两次 `E`），配合按住连发，轨迹会更接近连续运动
- 夹爪闭合前先 `U` 张开到位（默认步长 0.02 rad 时，行程 1.745 rad 需要约 88 步 —— **按住 `W` 连发**更快，或先按 `Q` 把步长临时调大）
- 抬升要慢，一次一步

### 4.4 数据采集（一条命令）

```bash
bash ~/leisaac/custom_joint/collect_joint.sh \
     --episodes 15 --episode_time 60 --reset_time 15 \
     --dataset datasets/sf_joint_v1.hdf5 \
     --start_x 2.70 --start_y 1.05 --start_yaw 3.1416
```

它内部依次完成：

```
检查端口/数据集 → 启动关节仿真 → 等桥接 :5560 就绪 → 调 collect_driver.py
→ 按条目计时（开录/保存/复位）→ 让仿真优雅退出 → 打印统计与转换命令
```

**参数**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--episodes N` | 15 | 录几条 |
| `--episode_time S` | 60 | 每条多少秒 |
| `--reset_time S` | 15 | 条间停多少秒 |
| `--dataset PATH` | `datasets/sf_joint_<月日_时分>.hdf5` | 必须不存在 |
| `--task_desc TEXT` | `把香蕉放进收纳盒` | 转换/训练用，同一批数据要一致 |
| `--start_at ZONE` | `shelf` | shelf / transfer / home / park |
| `--start_x/y/yaw` | — | 自定义起点（优先级高于 `--start_at`） |
| `--no_cameras` | 关 | **不推荐**：训练/推理都要图像 |
| `--keep_sim` | 关 | 采集结束不关仿真（调试） |
| `--force` | 关 | 跳过端口占用检查 |

**两个推荐作业位**

| 目标 | 命令参数 | 说明 |
|---|---|---|
| **香蕉**（+Y 端） | `--start_x 2.70 --start_y 1.05 --start_yaw 3.1416` | 右臂到香蕉 0.35 m |
| **茄子**（−Y 端） | `--start_x 2.70 --start_y 0.68 --start_yaw 3.1416` | 左臂到茄子 0.37 m |

> 三个货物沿 Y 间隔 0.38 m，一个车位只覆盖相邻两件；**换目标要换车位**。

**采集时的节奏**
- 采集模式已自动接管（不需要按 `B`），到时间自动保存、自动复位、自动下一条
- 中途丢弃当前条目：在运行 `collect_joint.sh` 的终端按 `←`；提前结束按 `→`
- 出现 `[bi-joint-keyboard] 检测到仿真复位 → 目标角已重新对齐` 属正常现象（每条开始都会复位）

### 4.5 采集之后

```bash
LR=~/miniconda3/envs/leisaac-lerobot-sim/bin/python
cd ~/leisaac

# ① 转 LeRobot v3
$LR scripts/convert/hdf5_to_lerobot_v3.py \
    --hdf5 datasets/sf_joint_v1.hdf5 --repo_id sf_joint_v1 \
    --root ~/leisaac/datasets/lerobot --task "把香蕉放进收纳盒" --fps 30 --verify

# ② 训练 ACT（示例超参，按显存调整）
$LR -m lerobot.scripts.lerobot_train \
    --dataset.repo_id=sf_joint_v1 --dataset.root=~/leisaac/datasets/lerobot/sf_joint_v1 \
    --policy.type=act --policy.device=cuda \
    --output_dir=outputs/act_sf_joint_v1 --steps=20000 --batch_size=8

# ③ 起策略服务端（新终端）
$LR scripts/evaluation/act_action_server.py --checkpoint outputs/act_sf_joint_v1 --port 5556

# ④ 仿真推理（关节入口 + 12 维动作空间）
#    ★ 不要直接加 --enable_policy：官方脚本在"启动即策略"时第一帧 policy_obs 还是 None，会崩
#    正确做法：用 --record 挂一个空 recorder 激活观测组，等仿真跑起来后再切 policy
bash ~/leisaac/custom_joint/ros2_chassis_teleop_joint.sh \
     --start_x 2.70 --start_y 1.05 --start_yaw 3.1416 --enable_cameras \
     --record --dataset_file /tmp/infer_dummy.hdf5 \
     --policy_type local-act --policy_port 5556

# ⑤ 等日志出现 [chassis] t=... 在刷之后，用容器指令切到策略
python3 - <<'PY'
import socket, json
s = socket.create_connection(("127.0.0.1", 5560))
s.sendall((json.dumps({"arm_source": "policy"}) + "\n").encode())
s.close()
PY
```

出现以下两行即表示连接成功：

```
[arm] 策略已连接：local-act @ 127.0.0.1:5556
[policy] 已推理 20 步（chunk 剩 80）
```

> 推理时对应关系：**12 维策略 ↔ 12 维动作空间**。用官方入口时需写 `--teleop_device bi-so101leader`（无硬件也能跑，设备建不起来只警告），但同样要避开"启动即策略"的 bug。

### 4.6 与官方流程对照

| PDF/官方步骤 | 本扩展是否需要改 |
|---|---|
| 数据转换 `hdf5_to_lerobot_v3.py` | **不用改**（走 12 维分支，弧度→电机值） |
| ACT 训练 `lerobot-train` | **不用改** |
| 策略服务端 `act_action_server.py` | **不用改** |
| 仿真推理 | 设备名/入口换成关节版（见 4.5 ④） |
| 采集入口 | 换成 `collect_joint.sh` |

---

## 5. 原理（简述）

`run_joint_teleop.py` 在 **Kit App 启动之后、任务配置被 import 之前**替换 4 个函数：

1. `action_process.init_action_cfg` → 新设备映射到 `JointPositionAction`（12 维）
2. `action_process.preprocess_device_action` → 12 维关节角（弧度）透传
3. `sim_modes.build_device` → 构造 `BiJointKeyboard`
4. `BiArmTaskEnvCfg.use_teleop_device` → 新设备也关闭机械臂重力

另有一处**策略客户端**补丁：过滤场景中未进观测组的相机（`preview`），否则推理时 `KeyError: 'preview'`。

替换只发生在**运行时内存**，磁盘上的发布包文件没有改动。

**锁死机制**：设备每帧输出绝对关节角（12 维）。非选中关节的目标保持不变，PD 误差不为 0 → 会抵抗外力；选中关节由 `W`/`S` 改变。

**复位同步**：每帧检查 `env.episode_length_buf` 是否回退；一旦检测到复位（`collect.sh` 的条目切换是程序化复位），就把目标角重新对齐到当前实际角，避免下一条开始时手臂“弹”回上一轮的目标。

---

## 6. 风险提示（**需逐条确认**）

### 6.1 运行时补丁的脆弱性

补丁依赖发布包内部函数名（`init_action_cfg` / `preprocess_device_action` / `build_device` / `use_teleop_device`）。**发布包升级后可能失效**。

- 症状：报错 `NotImplementedError: Not implemented for this device now: bi_joint_keyboard`，或动作维度仍是 16
- 处理：对照 `joint_patch.py` 里的 4 个替换点检查新版本同名函数是否还在

### 6.2 数据不能混用

- **12 维关节数据**（本扩展 / 主手）与 **16 维 IK 数据**（官方 `bi-keyboard`）**语义不同，不能混在同一个数据集里**
- 建议文件名区分：`*_joint.hdf5`
- 一份数据集对应一个任务描述、一个步长风格

### 6.3 物理参数 = 官方原版

本扩展**不修改任何物理参数**（曾尝试提高货物摩擦以帮助抓取，后已回退）。
当前抓取难度就是官方难度：香蕉表面光滑、夹爪开口有限，**容易“夹住但滑落”**。

- 建议：闭爪后停 1 秒再抬；抬升要慢；夹中段（重心）
- 若确实抓不住，可再评估“提摩擦”方案，但要意识到**评测环境若为官方原版，策略可能表现不同**

### 6.4 录制频率与 `--fps`

实际录制步频约 **14–17 Hz**（三路相机 + 录制），而转换命令沿用官方 `--fps 30`。

- 影响面：只影响**视频时间戳/元数据**，不改变帧顺序与训练样本内容
- 需要严格实时对应时，可按 `帧数 / 每条秒数` 计算实际 fps 传给转换脚本

### 6.5 采集结束必须优雅退出

采集模式下仿真由 `--shutdown` 指令优雅退出并刷盘。

- **不要**在采集中途 `kill -9`：会丢最后一条的元数据
- 中断时用 `Ctrl-C`（`collect_joint.sh` 有 trap，会收尾）

### 6.6 自动接管会产生“碎条目”

采集模式（`JOINT_KEYBOARD_AUTO_START=1`）在仿真就绪后立即接管手臂，会先产生一条 **8 帧左右、`success=False`** 的碎条目。

- 转换默认 `EXPORT_SUCCEEDED_ONLY`（只导出成功条目），会被自动跳过
- 无功能影响，只是文件略大

### 6.7 桥接端口单客户端

TCP `:5560` 同一时刻只服务一个客户端。

- 采集驱动与 ROS2 桥接**不能同时连**
- 旧仿真没关会占端口：`pkill -f run_joint_teleop`，或给 `collect_joint.sh` 加 `--force`（不推荐）

### 6.8 键盘精度有限

- 默认步长 0.02 rad（约 1.1°），轨迹已比较平滑；从 0.08 降到 0.02 会明显改善
- 若仍需更快移动：临时按 `Q` 加大步长，采关键动作前再按 `E` 调回来
- 键盘无法做到主手那种连续平滑，属固有差异

### 6.9 机械臂重力被关闭

与官方 `bi-keyboard` 一致，本设备默认关闭机械臂重力（否则不按键时会缓慢下塌）。

- 需要还原重力：给启动脚本加 `--arm_gravity`
- 关闭重力**不影响货物**：货物仍有重力，抓取手感不变

### 6.10 不要用“持续施力”夹持（实测结论）

曾尝试给夹爪增加“持续收紧”模式（把目标一直压向闭合限位）。实测结果：**夹爪会逐渐穿进物体（穿模），抓取反而失败**。

- 正确做法：用位置控制把夹爪合到物体上（两指接触即可），然后**保持该角度**
- 切换关节时夹爪目标本来就不变，**力度会自然保持**，不需要额外施力
- 若感觉握力不足：夹更靠重心、闭爪后停 1 秒、抬升放慢，而不是加大夹持力

### 6.11 评测/比赛环境差异

- 比赛若用官方原版仓库评测：12 维策略可配 `--teleop_device bi-so101leader` 运行（无需真机），但**必须提前实测一次**
- 比赛若要求现场用实体主手采集：本扩展只是“无主手时的替代方案”，不能替代硬件要求

---

## 7. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `NotImplementedError ... bi_joint_keyboard` | 用了官方入口启动（补丁没打） | 改用 `ros2_chassis_teleop_joint.sh` |
| 动作维度仍是 16 | 同上，或 `--teleop_device` 写错 | 检查启动命令 |
| `[joint-patch] 模块重绑检查: FAILED` | 发布包函数签名变了 | 对照 `joint_patch.py` 更新补丁点 |
| `端口 5560 已有服务在监听` | 旧仿真未关 | `pkill -f run_joint_teleop` |
| `数据集已存在` | 重名 | 换名字或删旧文件 |
| 键盘按键无反应 | 窗口未聚焦 / 没按 `B` | 点一下仿真窗口；按 `B` |
| 采集后没有 success 条目 | 没保存 / 中途 kill | 用 `collect_joint.sh` 并让它优雅退出 |
| 手臂“弹回”旧姿态 | 复位后目标未对齐（旧版本） | 确认日志有 `检测到仿真复位 → 目标角已重新对齐` |
| 夹爪夹不住 | 官方物理 + 步长过大 | 夹中段、慢抬、闭爪后停 1 秒 |
| `TypeError: 'NoneType' object is not subscriptable`（policy_obs） | 官方 bug：`--enable_policy` 启动即策略，第一帧还没观测 | 用 §4.5 ④ 的"先起仿真再切 policy"流程 |
| `KeyError: 'preview'` | 场景里多一个相机没进观测组 | 补丁⑤ 已过滤；确认用的是 joint 入口启动 |

---

## 8. 文件清单

| 文件 | 作用 |
|---|---|
| `bi_joint_keyboard.py` | 12 维关节键盘设备（键位、锁死、连发、复位） |
| `joint_patch.py` | 4 处运行时补丁 |
| `run_joint_teleop.py` | 启动器：App 就绪后打补丁，再运行官方仿真脚本 |
| `ros2_chassis_teleop_joint.sh` | 交互模式入口（参数同官方脚本） |
| `collect_joint.sh` | **一条命令采集**（起仿真 + 调驱动 + 收尾 + 打印转换命令） |
| `install.sh` | 一键安装到 `~/leisaac/custom_joint` |
| `SHA256SUMS` | 文件校验值 |
| `README.md` | 本文件 |

安装位置：`~/leisaac/custom_joint/`（与发布包隔离）

---

## 9. 转换加速与单位修正（2026-10-31）

### 9.1 `convert_parallel.py`（推荐替代官方转换脚本）

```bash
LR=~/miniconda3/envs/leisaac-lerobot-sim/bin/python
cd ~/leisaac
$LR -u custom_joint/convert_parallel.py \
    --hdf5 datasets/joint_control/train/sf_joint_all.hdf5 \
    --repo_id sf_joint_all_deg --root datasets/lerobot \
    --task "把香蕉放进收纳盒" --fps 30 --verify \
    --image_writer_processes 8 --image_writer_threads 4
```

改进点：

| 项 | 官方脚本 | 本脚本 |
|---|---|---|
| 读图 | 逐帧 `ds[t]`（每帧解压一个 chunk，55 ms/帧/相机） | **分块 `ds[s:e]`**（整块解压一次） |
| 写图 | 主线程串行 | **8 进程 × 4 线程** |
| 实测吞吐 | 7.5 帧/秒 | **约 90 帧/秒**（36,577 帧约 7 分钟） |

### 9.2 ⚠️ 官方单位 bug（必须用本脚本）

官方 `convert_leisaac_action_to_lerobot()` 把输入当作**度**，而 IsaacLab/HDF5 里是**弧度**；
推理端 `convert_lerobot_action_to_leisaac()` 又乘 `π/180` → 往返测试 `1.0 → 0.0175`，
**策略动作被缩小 57 倍**，表现为"机器人几乎不动"。

本脚本已修正：转换前 `np.degrees(action)`；`joint_patch.py` 里推理状态也先转度
（开关 `JOINT_STATE_IN_DEGREES=0` 可关闭）。
