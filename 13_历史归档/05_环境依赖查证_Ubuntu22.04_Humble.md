# LeIsaac 环境 / 依赖查证（目标机：Ubuntu 22.04 + 原装 ROS 2 Humble）

> 查证时间：本会话；查证方式 = **读仓库真实文件 + 跑本机实测命令 + 对照 NVIDIA / ROS 官方文档**。
> 每条结论都标了来源：`[仓库]`=从文件读出来的事实，`[实测]`=本机跑命令得到的输出，`[官方]`=官方文档。
>
> ⚠️ **版本说明**：旧版 "Isaac Sim **5.1.0** + IsaacLab **2.3.0** + Python 3.11" 配置已经过时。当前代码的真实栈是 **Isaac Sim 6.0.1 + IsaacLab 3.0.0（Python 3.12）**，依据：
> - `[仓库]` `leisaac/dependencies/IsaacLab/VERSION` = `3.0.0`；`git -C dependencies/IsaacLab describe` = `perf-2026-04-17…`
> - `[仓库]` `dependencies/IsaacLab/source/isaaclab/pyproject.toml`：`version = "17.0.1"`，**`requires-python = ">=3.12"`**
> - `[仓库]` `ISAACSIM_DIR` **没有写死的默认值**：由 `reproduce/leisaac_env.sh` 按候选清单自动探测
>   （`$REPO/../isaac-sim-*`、`$HOME/isaac-sim-*`、`$HOME/Downloads/isaac-sim-*`、`/opt/isaac-sim-*` …），
>   可用环境变量或 `reproduce/local.env` 覆盖。只有 `reproduce/make_release_zip.sh` 的自检兜底值写死为
>   `/home/vedal/WorkStation/isaac-sim-6.0.1`（**仅开发机，赛队用不到**）。
> - `[实测·仅本机]` `/home/vedal/WorkStation/isaac-sim-6.0.1/python.sh -c "import sys;print(sys.version)"` → `3.12.13`（build 串里是 `GCC 11.4.0`）
>
> 下文全部按 **6.0.1 + IsaacLab 3.0.0** 写。5.1.0 那套只在 §6 当作历史/回退提及。

---

## 0. 一句话结论

这个项目不是"一个 Python 项目"，而是 **三套互相隔离、语言版本都不同的运行环境**，其中只有第三套跟 ROS 2 有关：

| 环境 | 解释器 | 干什么 | ROS 2 需要吗 |
|---|---|---|---|
| **A 仿真环境** | Isaac Sim 6.0.1 自带 **Python 3.12.13**（standalone，不走 conda） | 场景 / 遥操 / 数采 / 转换 / 推理（仿真侧） | ❌ 完全不需要 |
| **B 学习环境** | 自建 conda 环境 **Python 3.12** | HDF5→LeRobot 转换、ACT 训练、策略服务端 | ❌ 完全不需要 |
| **C ROS 2 环境** | 系统 **Python 3.10**（Humble 自带） | 桥接客户端 + SLAM 建图 + Nav2 导航 + RViz | ✅ 就是它 |

**关键点（能省掉一大半工作量）**：**遥操 / 数采 / 转换 / 训练 / 推理这 5 件事和 ROS 2 一点关系都没有**，
只有 **底盘遥控 / 建图 / 导航** 这 3 件事要 ROS 2。而且项目**不使用** Isaac Sim 自带的 `isaacsim.ros2.bridge`
—— `[仓库]` 全仓库没有任何 `isaacsim.ros2` 的 import，桥接是项目自己写的 **TCP socket**（仿真侧 `SimBridgeServer` :5560 ↔ ROS2 侧 `scripts/ros2_leisaac_bridge.py`）。
所以 **不需要编译 ROS 2 工作空间、不需要 colcon、不需要 rosdep、不需要装 Isaac Sim 的 ROS 2 扩展**。

---

## 1. 硬件与操作系统（`[官方]` NVIDIA Isaac Sim 6.0 需求 + `[实测]` 本机对照）

| 项 | 官方最低 | 官方推荐 | 本机现状（对照） | 结论 |
|---|---|---|---|---|
| OS | **Ubuntu 22.04 / 24.04** | 同 | Ubuntu 26.04 LTS | ✅ **22.04 是官方支持版本**（本机 26.04 反而不在支持列表里） |
| CPU | i7 7代 / Ryzen 5，4 核 | 8 核 | 32 核 | ✅ |
| 内存 | **32 GB** | 64 GB | 30 GB | ⚠️ 略低于最低值，复杂场景 + 训练要留意 |
| 硬盘 | **50 GB SSD** | 500 GB | 剩 685 GB | ✅ 但实测占用很大，见下 |
| GPU | **RTX 4080** | RTX 5080 | RTX 5070 Ti Laptop | ⚠️ 移动版，低于"最低桌面卡"档 |
| 显存 | **16 GB** | 16 GB | **12 GB** | ❌ **低于最低要求** —— 这是仓库里一堆 OOM 踩坑的根因 |
| 驱动 | **Linux 580.95.05** | 580.95.05 | 580.173.02（已因自动升级失效，见 §5） | ⚠️ 必须 ≥580，且**内核模块与用户态库版本要一致** |

来源：
- Isaac Sim 6.0 需求页 <https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html>
  （OS = Ubuntu 22.04/24.04；GPU min RTX 4080；VRAM min 16 GB；Driver Linux 580.95.05）
- 5.1.0 需求页（含"该版本已不再支持"提示）<https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>

**磁盘实测占用**（`[实测]` `du -sh`）：

| 项 | 占用 |
|---|---|
| `isaac-sim-6.0.1/`（解压后） | **38 GB**（下载 zip 本身 12.1 GB） |
| `leisaac/datasets/`（HDF5 演示数据） | 17 GB |
| `leisaac/assets/`（USD 场景/机器人） | 2.0 GB |
| conda `leisaac-lerobot-sim` | 7.9 GB |
| `outputs/`（ACT checkpoint） | 0.6 GB |
| **合计** | **≈ 65 GB 起，建议预留 ≥150 GB** |

> 22.04 注意：Isaac Sim 官方建议用 **`.run` 安装包**装驱动（不要只靠 `ubuntu-drivers`），
> 且 6.0.1 要求 **580.95.05** —— 22.04 的默认仓库驱动通常偏旧（如 535/550），**必须手动装 580 系**。

---

## 2. 环境 A：Isaac Sim 6.0.1 + IsaacLab 3.0.0（仿真侧）

**这是整个项目最重的一块，也是唯一"必须"装的东西**（遥操/数采/转换/推理全都要它）。

| 组件 | 版本 | 来源 / 安装方式 |
|---|---|---|
| Isaac Sim | **6.0.1** standalone | `[仓库]` `isaac-sim-6.0.1.zip`（12.1 GB，来自 `downloads.isaacsim.nvidia.com`），解压即用；提供 `./python.sh`（Python 3.12.13） |
| IsaacLab | **3.0.0**（分支 `release/3.0.0`） | `[仓库]` git submodule `dependencies/IsaacLab`；用 Isaac Sim 的 `python.sh -m pip install -e` 装 `source/isaaclab`、`source/isaaclab_assets`、`source/isaaclab_tasks` |
| LeIsaac | 本仓库 `source/leisaac` | `[仓库]` editable：`python.sh -m pip install -e source/leisaac` |
| PyTorch | 随 Isaac Sim 6.0.1 自带 | `[仓库]` Isaac Sim python 里已含 torch |
| 必需环境变量 | `OMNI_KIT_ACCEPT_EULA=YES`、`PRIVACY_CONSENT=Y` | `[仓库]` 所有 `reproduce/*.sh` 都设了；**无头/自动化运行必须设**，否则卡在交互式 EULA |
| 可视化器 | `--visualizer kit` | `[仓库]` `ros2_chassis_teleop.sh:67` —— **IsaacLab 3.0 不显式选可视化器会强制 headless**，开窗必须加 |

**IsaacLab pyproject 的第三方依赖集中在它自己的根 `pyproject.toml`**（`[仓库]` 子模块 `source/isaaclab/pyproject.toml` 里 `dependencies = []`，
注释写明"single source of truth for the uv workspace"），所以**不要**单独 `pip install isaaclab`，要走 §7 的源码 editable 流程。

**资源全部本地**：`[仓库]` `grep -r "omniverse://" source/leisaac` 无匹配；场景 USD 都走
`assets/scenes/...`（`kitchen_with_orange` / `smart_factory` / `table_with_cube` 等），**运行时不依赖 Nucleus / 在线资产服务器**。
（但 Isaac Sim 本体首次运行若用到官方 Extension 缓存，仍建议联网。）

---

## 3. 环境 B：lerobot 环境（训练 / 转换 / 策略服务端）

`[实测]` 本机 `leisaac-lerobot-sim` 的实际版本（这是**已验证可用**的一套，直接照抄）：

| 包 | 版本 | 为什么必须这个 |
|---|---|---|
| Python | **3.12.14** | `[实测]` conda 环境；与仿真侧 3.12 同代，便于共用脚本 |
| `lerobot` | **0.4.2** | `[仓库]` `pyproject.toml` extras `lerobot = ["lerobot==0.4.2"]`；`[实测]` 能加载仓库现成 checkpoint |
| `torch` | **2.7.1+cu128** | `[仓库]` 历史实测：pip 默认给 `+cu126`，**不含 sm_120 内核**，Blackwell 卡上会报 `no kernel image is available`。**必须显式写 `torch==2.7.1+cu128`** |
| `torchvision` | 0.22.1+cu128 | 同上 |
| `draccus` | **0.10.0** | `[仓库]` 0.11.x 的 `ChoiceRegistry` API 变了，lerobot 0.4.2 起不来 |
| `datasets` | 4.1.1（`>=4.0.0,<4.2.0`） | lerobot 0.4.2 的约束 |
| `huggingface-hub` | 0.35.3（`<0.36.0`） | 新版 transformers 要求 `>=1.5.0` 会冲突 → **服务端只能用这个环境起** |
| `grpcio` / `protobuf` | 1.73.1 / 6.31.0 | 只有走 gRPC 推理才用得上；**当前实际在用 TCP 直连**，所以是可选 |
| `h5py` | 3.16.0 | `[仓库]` `scripts/convert/hdf5_to_lerobot_v3.py` 直接 `import h5py` 读 HDF5 |
| `av`（PyAV） | 15.1.0 | `[仓库]` 训练**必须** `--dataset.video_backend=pyav`；本环境 `torchcodec` 缺 FFmpeg 共享库 |
| `pillow` | 12.3.0 | `[仓库]` `scripts/evaluation/act_action_server.py` 用 `PIL.Image` 解码 base64 图像 |

安装顺序（`[仓库]` 历史实测，含 3 个坑）：

```bash
conda create -n leisaac-lerobot-sim python=3.12 pip -y --override-channels -c conda-forge
<env>/bin/python -m pip install "lerobot[async]==0.4.2"
<env>/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.7.1+cu128" "torchvision==0.22.1+cu128"
<env>/bin/python reproduce/check_lerobot_env.py --device cuda    # 自检
```
> 坑1：直接 `conda create` 会被 Anaconda 默认频道的 ToS 拦住（`CondaToSNonInteractiveError`）→ 加 `--override-channels -c conda-forge`。
> 坑2：只写 `torch==2.7.1` 时 pip 认为 `+cu126` 已满足、**不会换成 cu128**。
> 坑3：**不要** `conda create --clone` 别人的环境（会把对方的 editable 安装一起继承过来，新环境不独立）。

---

## 4. 环境 C：Ubuntu 22.04 + ROS 2 Humble（只有底盘那三条链要）

### 4.1 已装了 Humble —— 还需要补这些包

`[仓库]` 代码实际用到的 ROS 2 包/消息（从 `import` 与 launch 的 `package=` 反查得到）：

| 需要的包 | 被谁用到（`[仓库]` 证据） |
|---|---|
| `ros-humble-ros-base` | `rclpy`、`tf2_ros`、`geometry_msgs`/`nav_msgs`/`sensor_msgs`/`std_msgs`/`rcl_interfaces`/`lifecycle_msgs` —— `scripts/ros2_leisaac_bridge.py`、`scripts/nav2_config/nodes/*.py` |
| `ros-humble-navigation2` | `nav2_msgs.action.NavigateToPose`（`goal_client_node.py`）+ nav2.yaml 里的 `nav2_amcl / nav2_controller / nav2_planner / nav2_behaviors / nav2_bt_navigator / nav2_map_server / nav2_lifecycle_manager / nav2_mppi_controller / nav2_smoother / nav2_rotation_shim_controller / nav2_waypoint_follower` |
| `ros-humble-nav2-bringup` | ⚠️ **仓库代码里其实没直接引用**（`[仓库]` 全仓库 grep 无 `nav2_bringup`，nav2 各节点是被逐个 `Node(package="nav2_amcl"…)` 起来的）。它只是 `ros-humble-navigation2` 的依赖会被顺带装上，旧版说明曾将它作为保险项显式列出 |
| `ros-humble-slam-toolbox` | `slam_toolbox.srv.SaveMap`（`save_map_node.py`）+ `async_slam_toolbox_node` |
| `ros-humble-teleop-twist-keyboard` | `ops/teleop.launch.py`、`ops/mapping.launch.py`（键盘遥控） |
| `ros-humble-rviz2` | `ops/*.launch.py` 的 `rviz:=true` |

一键版：

```bash
sudo apt update
sudo apt install -y ros-humble-ros-base ros-humble-navigation2 ros-humble-nav2-bringup \
                    ros-humble-slam-toolbox ros-humble-teleop-twist-keyboard ros-humble-rviz2
```

### 4.2 **明确不需要**的东西（别白装，仓库文档这里有过时信息）

| 东西 | 结论 | 依据 |
|---|---|---|
| `colcon` / `rosdep` / 建工作空间 | ❌ **不需要** | `[仓库]` `ops/*.launch.py` 一律用 `ros2 launch <文件路径>` 直接启动，靠 `__file__` 推路径，**不是 ament 包**；`launch_utils.py` 只用 `launch.actions` |
| Isaac Sim 的 `isaacsim.ros2.bridge` + `IsaacSim-ros_workspaces` 编译 | ❌ **不需要** | `[仓库]` 全仓库无 `isaacsim.ros2` import；桥接是自写 TCP（`:5560`） |
| `ros-humble-twist-mux` | ❌ 未使用 | `[仓库]` 全仓库无引用（仅旧版说明提及） |
| `ros-humble-foxglove-bridge` | ❌ 未使用 | 同上 |
| `duojin01_teleop` 包 | ❌ **仓库里没有这个包**，且已被 `teleop_twist_keyboard` 取代 | 旧版说明曾列出该命令，但当前代码中没有；duojin01 只是"设计参考"（见 `ops/README.md`） |

### 4.3 Python 版本冲突（22.04 上最需要小心的一条）

`[官方]` Humble 绑 **Python 3.10**（系统 python3），Isaac Sim 6.0.1 自带 **Python 3.12**：

- ROS 2 侧的脚本**必须**用系统 Python 3.10 跑。`[仓库]` `bridge.launch.py` 已经用
  `sys.executable`（= `ros2 launch` 自己的解释器）去起桥接子脚本，**规避了 conda 抢 `python3` 的坑**，
  所以这条已经处理好了 —— 但自己手敲 `python3 xxx` 时仍要注意。
- **绝对不要**在同一个终端里既 `source /opt/ros/humble/setup.bash` 又跑 Isaac Sim 的 `python.sh`：
  两边的 `PYTHONPATH` / `LD_LIBRARY_PATH` 会互相污染。`README.md` §0 已说明，
  且 `reproduce/*.sh` 里都 `unset CONDA_PREFIX …`。
- Isaac Sim 自己要用 ROS 2 的话才需要匹配 Python 版本；本项目**不用**它的 ROS 2 桥，所以这个矛盾对本项目不成立。

### 4.4 硬件相关（只有"真主手遥操/数采"才需要）

| 依赖 | 用途 | 状态 |
|---|---|---|
| 两个 SO101 主手 + `/dev/ttyACM0`、`/dev/ttyACM1` | 遥操 / 数采 | `[仓库]` `README.md` §5；**没有主手可用 `--teleop_device keyboard` 兜底** |
| `feetech-servo-sdk`、`pyserial` | 主手串口驱动 | `[仓库]` `pyproject.toml` 正式依赖，装 `leisaac` 时自动带上 |
| `pygame>=2.5.1,<2.7.0` | 手柄设备 | 同上（可选功能） |
| `pyzmq>=27.0.0` | 远程遥操 / GR00T ZMQ 策略 | `[仓库]` extras `remote`/`gr00t`；**历史实测时本机三个环境都没装**，要用得 `pip install pyzmq` |
| `deepdiff`、`psutil` | 配置比对、进程/显存监控 | `[仓库]` `pyproject.toml` 正式依赖 |

---

## 5. Ubuntu 22.04 特有的坑（本次查证最有价值的部分）

### 5.1 `reproduce/compat_libs_isaac6/` 在 22.04 上大概率是**无用甚至悬空**的

`[实测]` 这个目录里四个"兼容库"全是**指向 snap 的软链**：

```
compat_libs_isaac6/libxml2.so.2      -> /snap/mesa-2404/1781/mesa-2404/usr/lib/x86_64-linux-gnu/libxml2.so.2.9.14
compat_libs_isaac6/libicuuc.so.74    -> /snap/mesa-2404/1781/.../libicuuc.so.74.2
compat_libs_isaac6/libicudata.so.74  -> /snap/mesa-2404/1781/.../libicudata.so.74.2
compat_libs_isaac6/libicui18n.so.74  -> /snap/mesa-2404/1781/.../libicui18n.so.74.2
```

而 `[实测]` Isaac Sim 6.0.1 的 kit 日志里**唯一**缺的共享库是（`kit/logs/Kit/Isaac-Sim Python/6.0/kit_20260911_171839.log:3702`）：

```
[Error] [omni.ext._impl._internal] Failed to import python module asset_converter_native_bindings …
        Error: libxml2.so.2: cannot open shared object file: No such file or directory
```

对照 22.04：

| 库 | Ubuntu 26.04（本机） | **Ubuntu 22.04（机器）** |
|---|---|---|
| `libxml2.so.2` | ❌ 只有 `libxml2.so.16`（libxml2 2.14） | ✅ **自带**（jammy 的 libxml2 2.9.x 提供 `libxml2.so.2`） |
| `libicu74` | ❌ 只有 `libicu78` | ❌ **没有**（`[官方]` jammy 是 **libicu70**） |

结论：
1. **那个唯一的真实报错（asset_converter / URDF-MJCF 导入）在 22.04 上不存在**，因为 `libxml2.so.2` 是原生的。
   → `reproduce/launch_gui.sh`、`open_kitchen_gui.sh`、`ros2_chassis_teleop.sh` 里那句
   `export LD_LIBRARY_PATH="$REPO/reproduce/compat_libs_isaac6:…"` 在 22.04 上**基本可以删掉**（悬空软链不致命，但会误导排查）。
2. `libicu74` 在本机只是 `libxml2.so.2.9.14`（noble 版本）的**传递依赖**，不是 Isaac Sim 直接要的
   —— 日志里除 `libxml2.so.2` 外**没有任何** `cannot open shared object`。
   所以 22.04 **不需要**额外找 `libicu74`。但如果实测出现 ICU 报错，就得从 24.04(noble) 取 `libicu74` 或换容器路线。
3. `[实测]` `python.sh` 里 Python 的 build 串是 `GCC 11.4.0` —— 正是 22.04 的默认 GCC，**对 22.04 是好消息**。

> 上机后请用这条命令验收"有没有缺库"，比读文档可靠：
> ```bash
> cd /path/to/isaac-sim-6.0.1
> ./python.sh -c "print('kit python ok')" 2>&1 | grep -i "cannot open shared object" || echo "无缺库"
> ```

### 5.2 驱动：必须 580 系，且**内核模块与用户态库版本要一致**

`[仓库]` 历史实测记录了真实事故：`unattended-upgrades` 把 `nvidia-driver-580-open`
从 `580.173.02` 升到 `580.178.04`，但**运行中的内核模块还是旧的** → `nvidia-smi` 报
`Failed to initialize NVML: Driver/library version mismatch`，Isaac Sim 直接跑不起来。
`[实测]` 本机**此刻**就是这个状态（`nvidia-smi` 报 `couldn't communicate with the NVIDIA driver`）——**重启即可恢复**。

22.04 上的动作：
```bash
sudo apt install -y nvidia-driver-580-open        # 或官方 .run 装 580.95.05
sudo reboot                                       # 装/升级驱动后必须重启，否则内核模块不匹配
nvidia-smi                                        # 应显示 Driver Version ≥ 580 且无报错
cat /proc/driver/nvidia/version                  # 内核模块版本，应与 nvidia-smi 一致
```

另外 `[仓库]` MIGRATION_ISAACSIM6.md 记录：**Isaac Sim 5.1.0 的 RTX 渲染器在 50 系（Blackwell）卡上必崩**
（驱动 595 段错误 / 580 下 `vkCreateRayTracingPipelinesKHR` 失败），只能 headless ——
这是**该项目从 5.1 迁到 6.0.1 的直接原因**，别按旧文档退回 5.1。

---

## 6. 安装入口与旧版配置说明

请按发布包 `INSTALL.md` 和 `reproduce/install_all.sh` 安装。

- `source/leisaac/pyproject.toml` 中保留了一些上游旧版元数据，尤其是 Isaac Sim 5.1.0 的 classifier 和 IsaacLab 2.3.0 的 extra；不要据此安装旧版本。
- `reproduce/install_native.sh` 是旧的 Isaac Sim 5.1.0 pip 安装路线，不是本发布包的安装入口。
- `reproduce/compat_libs/` 是旧版兼容库；本发布包的安装与启动方式以 `INSTALL.md`、`README.md` 为准。

---

## 7. Ubuntu 22.04 从零到能跑的完整清单

```bash
# ── ① 系统与驱动 ──────────────────────────────────────────────
# OS = Ubuntu 22.04 LTS（官方支持）；驱动 ≥ 580.95.05；GPU ≥ RTX 4080 / 16GB 显存；内存 ≥ 32GB；磁盘 ≥ 150GB
sudo apt install -y nvidia-driver-580-open && sudo reboot
nvidia-smi                                    # 验收：无 NVML mismatch

# ── ② Isaac Sim 6.0.1（standalone，38GB）──────────────────────
# 从 downloads.isaacsim.nvidia.com 下 6.0.1 的 zip，解压到 /path/to/isaac-sim-6.0.1
export ISAACSIM_DIR=/path/to/isaac-sim-6.0.1

# ── ③ IsaacLab 3.0.0 + LeIsaac（用 Isaac Sim 自带的 python.sh）──
cd /path/to/leisaac
git submodule update --init --recursive       # dependencies/IsaacLab 必须是 release/3.0.0（VERSION=3.0.0）
ln -sfn "$ISAACSIM_DIR" dependencies/IsaacLab/_isaac_sim
# ★ 跑之前先 unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE VIRTUAL_ENV
#   （IsaacLab 3.0 拒绝"下载版 Isaac Sim + 虚拟环境"的组合）
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE VIRTUAL_ENV
# ★ 用 IsaacLab **自带的安装入口**：它会装**全部 14 个子包**
#   （isaaclab / _physx / _assets / _tasks / _newton / _rl / _visualizers / _mimic / _teleop …）
cd dependencies/IsaacLab && ./isaaclab.sh --install && cd ../..
"$ISAACSIM_DIR/python.sh" -m pip install -e source/leisaac
# ⚠️ 别只手动装 isaaclab / isaaclab_assets / isaaclab_tasks 这三个就完事 ——
#    leisaac 还**直接 import 了 `isaaclab_physx`**（`utils/physx_compat.py`），
#    漏了它 PhysX 参数会静默走到 2.x 回退分支、不生效。`isaaclab.sh --install` 一次装全，最省事。

# ── ④ 冒烟测试（通过 = 环境复现成功；无头，约 1 分钟）─────────
export OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y
"$ISAACSIM_DIR/python.sh" reproduce/smoke_test_env.py --task LeIsaac-SmartFactory-v0 --headless --steps 60
#   开窗版本：bash reproduce/launch_gui.sh

# ── ⑤ lerobot 环境（转换/训练/策略服务端）────────────────────
conda create -n leisaac-lerobot-sim python=3.12 pip -y --override-channels -c conda-forge
/home/$USER/miniconda3/envs/leisaac-lerobot-sim/bin/python -m pip install "lerobot[async]==0.4.2"
/home/$USER/miniconda3/envs/leisaac-lerobot-sim/bin/python -m pip install \
    --index-url https://download.pytorch.org/whl/cu128 "torch==2.7.1+cu128" "torchvision==0.22.1+cu128"
/home/$USER/miniconda3/envs/leisaac-lerobot-sim/bin/python reproduce/check_lerobot_env.py --device cuda

# ── ⑥ ROS 2（Humble 已装，只补包）────────────────────────────
sudo apt install -y ros-humble-ros-base ros-humble-navigation2 ros-humble-nav2-bringup \
                    ros-humble-slam-toolbox ros-humble-teleop-twist-keyboard ros-humble-rviz2
#   验收：
source /opt/ros/humble/setup.bash
ros2 pkg list | grep -E "^(nav2_bringup|nav2_msgs|slam_toolbox|rviz2|teleop_twist_keyboard)$"
python3 -c "import rclpy; print('rclpy OK', __import__('sys').version)"   # 应是 3.10
#   ❗ 不要在同一个终端里再跑 isaac 的 python.sh

# ── ⑦ 跑一条链（两个终端）──────────────────────────────────
# 终端 1（宿主机，仿真+桥接）：先做完 ②③，再跑下面这条
bash reproduce/ros2_chassis_teleop.sh --headless --max_seconds 900 --lidar_stop_distance 0.45
# 终端 2（ROS2）：
cd /path/to/leisaac && source /opt/ros/humble/setup.bash
ros2 launch scripts/nav2_config/ops/teleop.launch.py        # 键盘遥控
# 建图：ros2 launch scripts/nav2_config/ops/mapping.launch.py rviz:=true
# 导航：ros2 launch scripts/nav2_config/ops/navigation.launch.py goal:="2.40 -1.70 0" localization:=odom
```

---

## 8. 上机验收清单（每条都能一条命令判定）

| # | 检查项 | 命令 | 期望 |
|---|---|---|---|
| 1 | 系统版本 | `lsb_release -ds` | `Ubuntu 22.04.x LTS` |
| 2 | 驱动 | `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` | 显存 ≥16GB、driver ≥580、无 NVML 报错 |
| 3 | Isaac Sim Python | `"$ISAACSIM_DIR/python.sh" -c "import sys;print(sys.version)"` | `3.12.x` |
| 4 | 缺共享库 | `"$ISAACSIM_DIR/python.sh" -c "print(1)" 2>&1 \| grep "cannot open shared object"` | **无输出**（22.04 上不该再出现 `libxml2.so.2`） |
| 5 | IsaacLab 版本 | `cat dependencies/IsaacLab/VERSION` | `3.0.0` |
| 6 | IsaacLab 可导入 | `"$ISAACSIM_DIR/python.sh" -c "import isaaclab;print(isaaclab.__version__)"` | 成功（失败常见原因：conda 没 unset） |
| 7 | leisaac 任务注册 | `"$ISAACSIM_DIR/python.sh" -c "import leisaac;print('ok')"` | `ok` |
| 8 | 冒烟测试 | `"$ISAACSIM_DIR/python.sh" reproduce/smoke_test_env.py --task LeIsaac-SmartFactory-v0 --headless --steps 60` | 退出码 0 |
| 9 | lerobot 环境 | `<lerobot-env>/bin/python reproduce/check_lerobot_env.py --device cuda` | 返回 `(100,12)` 动作块 |
| 10 | ROS 2 包 | `ros2 pkg list \| grep -E "^(nav2_bringup\|slam_toolbox\|rviz2\|teleop_twist_keyboard)$"` | 4 个都在 |
| 11 | rclpy 版本 | `python3 -c "import rclpy,sys;print(sys.version)"` | 3.10（Humble） |
| 12 | 桥接联通 | 起仿真后 `ros2 run tf2_ros tf2_echo map base_footprint` | 有 TF 输出 |

---

## 9. 参考来源

- Isaac Sim 6.0 系统需求（OS/GPU/显存/驱动）<https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html>
- Isaac Sim 5.1.0 需求页（含"已停止支持"提示）<https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>
- Isaac Sim Workstation 安装 / 兼容性检查器 <https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_workstation.html>
- Isaac Lab 3.0.0（IsaacSim 6.0 配对的 release 分支）<https://isaac-sim.github.io/IsaacLab/release/3.0.0-beta2/>
- Ubuntu jammy 自带 **libicu70**（非 libicu74）<https://packages.ubuntu.com/search?keywords=libicu70>
- 真实案例：Ubuntu 22.04 + Isaac Sim 6.0.1 + ROS 2 Humble 的 Python 3.12 / 3.10 版本冲突（第三方博客，仅作旁证）<https://velog.io/@yjseo_log/260910%EC%9A%B0%EB%B6%84%ED%88%AC-%EA%B0%9C%EB%B0%9C-%ED%99%98%EA%B2%BD-%EC%84%B8%ED%8C%85Ubuntu-22.04-LTS-Isaac-Sim-6.0.1-ROS-2-Humble>
- 发布包内参考：`README.md`、`INSTALL.md`、`source/leisaac/pyproject.toml`、
  `dependencies/IsaacLab/{VERSION,source/isaaclab/pyproject.toml}`、`scripts/nav2_config/`。
