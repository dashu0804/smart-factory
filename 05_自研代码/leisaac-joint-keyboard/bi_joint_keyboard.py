"""12 维关节键盘遥操（独立扩展，**不修改发布包任何文件**）。

设计目标
--------
1. **单关节控制**：按键只改一个关节的目标角，其余关节每帧锁到"当前实际角度"→ PD 误差为 0 → 不动。
2. **12 维动作空间**：输出 [左臂 6, 右臂 6]（5 关节 + 夹爪）的**绝对关节位置（弧度）**，
   与实体主手 `bi-so101leader` 完全一致 → 采出的数据可以直接走 ACT 推理链路。

键位
----
======================  ==========================================
键                       作用
======================  ==========================================
T                       切换左 / 右臂
1 2 3 4 5               选中该臂的第 1~5 个关节
                        1=shoulder_pan 2=shoulder_lift 3=elbow_flex
                        4=wrist_flex   5=wrist_roll
6                       选中夹爪
W / S                   选中关节  + / −  一个步长
Q / E                   步长 ×2 / ÷2（下限 0.01，上限 0.32 rad）
U / O                   夹爪 张开 / 闭合（= 选 6 再按 W/S 的快捷方式）
B / R / N               开始控制 / 重置本集 / 标记成功（沿用基础设备）
======================  ==========================================
"""

from __future__ import annotations

import os
import time

import carb
import numpy as np
from leisaac.devices.device_base import Device

#: 每条臂的关节顺序（与 JointPositionAction 的 joint_names 完全一致）
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
#: 含夹爪 = 6 个自由度
ALL_JOINTS = ARM_JOINTS + ["gripper"]

#: 按住连发间隔（秒）：按住 W/S/U/O 时每隔这么久自动走一个步长
REPEAT_INTERVAL = 0.10
#: 参与"按住连发"的键
HOLD_KEYS = ("W", "S", "U", "O")


class BiJointKeyboard(Device):
    """12 维关节键盘：1~6 选关节，W/S 调角度，Q/E 调步长。"""

    ARM_ENTITIES = {"left": "left_arm", "right": "right_arm"}
    #: 关节角上下限兜底（读不到 USD 限位时使用；单位 rad）
    _FALLBACK_LIMITS = np.asarray(
        [
            [-1.92, 1.92],   # shoulder_pan  ±110°
            [-1.745, 1.745],  # shoulder_lift ±100°
            [-1.745, 1.571],  # elbow_flex    -100°..90°
            [-1.658, 1.658],  # wrist_flex    ±95°
            [-3.0, 3.0],      # wrist_roll    （USD 未给，放宽）
            [-0.175, 1.745],  # gripper
        ],
        dtype=np.float64,
    )

    def __init__(
        self,
        env,
        sensitivity: float = 1.0,
        start_side: str = "left",
        joint_step: float = 0.02,
        min_step: float = 0.01,
        max_step: float = 0.32,
    ):
        super().__init__(env, "bi_joint_keyboard")

        self._min_step = float(min_step)
        self._max_step = float(max_step)
        self._step = float(np.clip(joint_step * sensitivity, self._min_step, self._max_step))

        self._active = start_side if start_side in self.ARM_ENTITIES else "left"
        self._sel = 0  # 0..4 = 关节，5 = 夹爪

        #: 当前按下的键（用于按住连发；同时用来屏蔽操作系统的自动重复事件）
        self._key_down: set[str] = set()
        #: key -> 上一次执行步长的时刻（time.monotonic）
        self._hold_since: dict[str, float] = {}
        #: 上一帧的 episode_length（用来检测仿真复位）
        self._last_ep_len: int | None = None

        self._assets: dict[str, object] = {}
        self._joint_ids: dict[str, list[int]] = {}
        self._target: dict[str, np.ndarray] = {}
        self._limits: dict[str, np.ndarray] = {}

        for side, entity in self.ARM_ENTITIES.items():
            try:
                asset = env.scene[entity]
            except KeyError as exc:
                raise KeyError(
                    f"场景里找不到 '{entity}' —— 本设备只能用在**双臂**任务上。"
                    f"可用实体: {list(env.scene.keys())}"
                ) from exc
            ids, _names = asset.find_joints(ALL_JOINTS, preserve_order=True)
            self._assets[side] = asset
            self._joint_ids[side] = list(ids)
            self._target[side] = self._read_pos(side)
            self._limits[side] = self._read_limits(side)

        #: 采集模式：设 JOINT_KEYBOARD_AUTO_START=1 时**不需要按 B**，仿真一起来就接管
        #  （录制完全交给采集驱动，避免"按 B 也开录"产生垃圾条目）
        self._started = os.environ.get("JOINT_KEYBOARD_AUTO_START", "0") == "1"

        print(
            f"[bi-joint-keyboard] 12 维关节键盘已就绪：当前控制 **{self._active}** 臂，"
            f"选中关节 **{self._joint_label()}**，步长 {self._step:.2f} rad\n"
            f"                   1~5 选关节 / 6 选夹爪 / W·S 调角度 / Q·E 调步长 / T 切臂 / B 开始"
        )

    # ── 读数 ────────────────────────────────────────────────────────────────
    def _read_pos(self, side: str) -> np.ndarray:
        jp = self._assets[side].data.joint_pos[0]
        if hasattr(jp, "torch"):
            jp = jp.torch
        arr = jp.detach().cpu().numpy().astype(np.float64)
        return arr[self._joint_ids[side]].copy()

    def _read_default(self, side: str) -> np.ndarray:
        """读该臂的**默认关节角**（= 仿真初始化时的位姿），用于单关节复位。"""
        data = self._assets[side].data
        for attr in ("default_joint_pos", "default_joint_position"):
            val = getattr(data, attr, None)
            if val is None:
                continue
            try:
                if hasattr(val, "torch"):
                    val = val.torch
                arr = val.detach().cpu().numpy()
                if arr.ndim == 2:
                    arr = arr[0]
                return arr[self._joint_ids[side]].astype(np.float64).copy()
            except Exception:  # noqa: BLE001
                break
        return np.zeros(6, dtype=np.float64)

    def _read_limits(self, side: str) -> np.ndarray:
        data = self._assets[side].data
        for attr in ("soft_joint_pos_limits", "joint_limits", "joint_pos_limits"):
            lim = getattr(data, attr, None)
            if lim is None:
                continue
            try:
                if hasattr(lim, "torch"):
                    lim = lim.torch
                arr = lim.detach().cpu().numpy()
                arr = arr[0] if arr.ndim == 3 else arr
                return arr[self._joint_ids[side]].astype(np.float64).reshape(6, 2)
            except Exception:  # noqa: BLE001 - 读不到就用兜底
                break
        return self._FALLBACK_LIMITS.copy()

    def _joint_label(self) -> str:
        return "gripper" if self._sel >= 5 else ARM_JOINTS[self._sel]

    def _check_env_reset(self) -> None:
        """检测仿真是否发生了 episode 复位（collect.sh 的条目切换是程序化复位，不按键）。

        复位后机械臂回到初始角，而设备的目标角还停在上一轮 —— 若不同步，下一条开始
        一按 B 就会"弹"回旧目标。这里用 episode_length_buf 归零/回退来判断。
        """
        buf = getattr(self.env, "episode_length_buf", None)
        if buf is None:
            return
        try:
            cur = int(buf[0].item())
        except Exception:  # noqa: BLE001
            return
        if self._last_ep_len is not None and cur < self._last_ep_len:
            self._sync()
            self._key_down.clear()
            self._hold_since.clear()
            print(
                "[bi-joint-keyboard] 检测到仿真复位 → 目标角已重新对齐到当前实际角"
                "（按住状态已清空）",
                flush=True,
            )
        self._last_ep_len = cur

    def _sync(self) -> None:
        """把两条臂的目标角同步到当前实际角度（B 开始 / R 复位 / 初始化时调用）。"""
        for side in self.ARM_ENTITIES:
            self._target[side] = self._read_pos(side)

    # ── 设备状态（每帧被调用）────────────────────────────────────────────────
    def get_device_state(self) -> np.ndarray:
        """返回 12 维绝对关节位置 [左臂 6, 右臂 6]。

        非选中关节：**保持各自的目标角不变**（刚性锁死）→ PD 会抵抗外力，
                    而不是"跟着实际角跑"（那样被碰一下就会漂走）。
        选中关节：保留累加的目标角，按限位裁剪。
        """
        # 仿真复位检测（程序化复位时自动重新对齐目标）
        self._check_env_reset()

        # 按住连发：到点就替用户"再按一次"
        now = time.monotonic()
        for key in list(self._hold_since):
            if now - self._hold_since[key] >= REPEAT_INTERVAL:
                self._apply_hold_key(key, quiet=True)
                self._hold_since[key] = now

        i = self._sel
        lo, hi = self._limits[self._active][i]
        self._target[self._active][i] = float(np.clip(self._target[self._active][i], lo, hi))
        return np.concatenate([self._target["left"].copy(), self._target["right"].copy()])

    def reset(self) -> None:
        self._sync()

    # ── 按键 ────────────────────────────────────────────────────────────────
    @staticmethod
    def _normalize(name: str) -> str:
        name = str(name)
        return name[4:] if name.startswith("KEY_") else name

    def _bump(self, sign: int, quiet: bool = False) -> None:
        i = self._sel
        lo, hi = self._limits[self._active][i]
        before = self._target[self._active][i]
        after = float(np.clip(before + sign * self._step, lo, hi))
        self._target[self._active][i] = after
        if quiet:
            return
        print(
            f"[bi-joint-keyboard] {self._active} {self._joint_label()}: "
            f"{before:+.3f} → {after:+.3f} rad",
            flush=True,
        )

    def _reset_selected_joint(self) -> None:
        """把**当前选中的关节**复位到默认角度（其余关节不受影响）。"""
        side, i = self._active, self._sel
        default = self._read_default(side)
        before = float(self._target[side][i])
        self._target[side][i] = float(default[i])
        print(
            f"[bi-joint-keyboard] 复位 {side} {self._joint_label()}: "
            f"{before:+.3f} → {float(default[i]):+.3f} rad（默认角）",
            flush=True,
        )

    def _change_step(self, factor: float) -> None:
        self._step = float(np.clip(self._step * factor, self._min_step, self._max_step))
        print(f"[bi-joint-keyboard] 步长 → {self._step:.3f} rad", flush=True)

    def _toggle_side(self) -> None:
        self._active = "right" if self._active == "left" else "left"
        # 切过来的这条臂：目标对齐当前实际角（从"现在的位置"继续操作，不会突然弹回旧目标）
        self._target[self._active] = self._read_pos(self._active)
        print(
            f"[bi-joint-keyboard] 现在控制 **{self._active}** 臂，"
            f"选中关节 **{self._joint_label()}**",
            flush=True,
        )

    def _on_keyboard_event(self, event, *args, **kwargs):
        # 先把 B / R / N 交给基类（开始 / 复位 / 标记成功）
        super()._on_keyboard_event(event, *args, **kwargs)

        name = self._normalize(self._key_name(event))

        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            # 操作系统会为"按住"持续发 KEY_PRESS；只认第一次，连发交给下面的计时器
            if name in self._key_down:
                return
            self._key_down.add(name)

            if name == "T":
                self._toggle_side()
            elif name in ("1", "2", "3", "4", "5", "6"):
                self._sel = int(name) - 1
                # 新选中的关节：目标对齐到它的当前实际角，避免一按 W 就"跳一大步"
                self._target[self._active][self._sel] = self._read_pos(self._active)[self._sel]
                print(
                    f"[bi-joint-keyboard] 选中 **{self._active} {self._joint_label()}**"
                    f"（步长 {self._step:.2f} rad）",
                    flush=True,
                )
            elif name in HOLD_KEYS:
                self._hold_since[name] = time.monotonic()
                self._apply_hold_key(name, quiet=False)
            elif name == "X":
                # 单关节复位（不影响其它关节）
                self._reset_selected_joint()
            elif name == "Q":
                self._change_step(2.0)
            elif name == "E":
                self._change_step(0.5)
            elif name in ("B", "R"):
                # 开始 / 复位时把目标重新对齐到当前角度，避免关节跳变
                self._sync()
                self._hold_since.clear()

        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self._key_down.discard(name)
            self._hold_since.pop(name, None)

    def _apply_hold_key(self, name: str, quiet: bool = True) -> None:
        """执行一次 W/S/U/O 的步长（quiet=True 时是被"按住连发"触发的，不刷屏）。"""
        if name == "U":
            self._sel = 5
            self._bump(+1, quiet=quiet)
        elif name == "O":
            self._sel = 5
            self._bump(-1, quiet=quiet)
        elif name == "W":
            self._bump(+1, quiet=quiet)
        elif name == "S":
            self._bump(-1, quiet=quiet)

    # ── 控制说明表 ──────────────────────────────────────────────────────────
    def _add_device_control_description(self):
        rows = [
            ["T", "switch LEFT / RIGHT arm"],
            ["1..5", "select joint (pan/lift/elbow/wrist_flex/wrist_roll)"],
            ["6", "select gripper"],
            ["W / S", "selected joint  + / -  one step"],
            ["Q / E", "step size  x2 / /2   (0.01 .. 0.32 rad)"],
            ["U / O", "gripper open / close"],
            ["X", "selected joint -> default angle (single-joint reset)"],
            ["hold", "W/S/U/O 按住 = 连续按步长移动"],
        ]
        for key, desc in rows:
            self._display_controls_table.add_row([key, desc])
