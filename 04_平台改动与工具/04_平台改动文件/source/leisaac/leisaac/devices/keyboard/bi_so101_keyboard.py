"""双臂 SO101 键盘遥操 —— 给**双臂任务**（智慧工厂场地 / 厨房）用的键盘设备。

为什么需要新写一个，不能直接用 `SO101Keyboard`：

    单臂的 `SO101Keyboard` 里写死了 `asset_name = "robot"`，那是**单臂任务**模板
    （`single_arm_env_cfg.py` 的 `robot: ArticulationCfg`）里的实体名。
    双臂场景（`BiArmTaskSceneCfg`）里只有 `left_arm` / `right_arm`，**没有 `robot`**
    → 实测会抛 `KeyError: "Scene entity with key 'robot' not found"`。

和单臂键盘的关系：

    · 键位、每键步长、末端笛卡尔增量控制方式**完全一致**（照搬，手感一样）
    · 区别只在：实体换成 left_arm/right_arm；按键只作用在**当前激活的那条臂**上；
      `T` 在两臂之间切换；动作空间从 8 维变成 **16 维 = [左臂 8, 右臂 8]**

动作空间（每臂 8 维，与单臂键盘的同名结构一致）::

    [dx, dy, dz, droll, dpitch, dyaw, d_shoulder_pan, d_gripper]
      └──── 末端位姿增量（gripper 自身系）────┘  └─ 关节增量 ─┘

⚠️ 与真主手（`bi-so101leader`）的 **12 维关节角**动作空间**不同**（16 vs 12）：
    `hdf5_to_lerobot_v3.py` 会自动识别（16 维 → `dim_i` 命名 + 原样存，不做数值转换），
    所以键盘数据**能正常转成 LeRobot 数据集并训练**；但**一份数据集里不要混两种设备**
    （动作语义不同）。详见操作指南 §5 / §7。

按键（`T` 是本设备新增的）::

    ============================== ================= =================
    Description                    Key               Key
    ============================== ================= =================
    Forward / Backward              W                 S
    Left / Right (肩部 pan)         A                 D
    Up / Down                       Q                 E
    Rotate (Yaw) Left / Right       J                 L
    Rotate (Pitch) Up / Down        K                 I
    Gripper Open / Close            U                 O
    **切换左/右臂**                  T
    ============================== ================= =================

夹爪是**锁存**的：按一下 `O` 就一直保持夹紧（松手也不松），按 `U` 才松开 ——
原因见 `gripper_latch.py` 顶部注释（相对关节动作松手即零力，香蕉会滑掉）。
"""

import os

import carb
import numpy as np

from ..device_base import Device, _key_event_kind, _key_name
from .gripper_latch import GripperLatch, _read_joint_angle

#: 每臂 8 维：末端位姿增量 6 + shoulder_pan 1 + 夹爪 1
_ARM_DIM = 8
#: 双臂合计 16 维，顺序 = [左臂 8, 右臂 8]（与 BiArmActionsCfg 的 4 个 term 顺序一致）
TOTAL_DIM = 2 * _ARM_DIM


class BiSO101Keyboard(Device):
    """双臂键盘遥操：`T` 切换左右臂，其余键位与单臂键盘一致。"""

    #: 两条臂对应的场景实体名（`device_type` 用下划线，与 BiSO101Leader 的命名约定一致）
    ARM_ENTITIES = {"left": "left_arm", "right": "right_arm"}

    def __init__(self, env, sensitivity: float = 1.0, start_side: str = "left"):
        super().__init__(env, "bi_so101_keyboard")

        if start_side not in self.ARM_ENTITIES:
            raise ValueError(f"start_side 只能是 'left' / 'right'，收到 {start_side!r}")

        self.pos_sensitivity = 0.01 * sensitivity
        self.joint_sensitivity = 0.15 * sensitivity
        # 仅“大臂左右”（shoulder_pan，A/D 键）的额外系数；1.0 = 与原行为完全一致。
        # 正式变量名为 LEISAAC_PAN_SENSITIVITY（采集参数包 P21）；
        # LEISAAC_KEY_PAN_SCALE 是 2026-11-14 首次采集时使用的旧名，保留兼容。
        self.pan_sensitivity = self.joint_sensitivity * float(
            os.environ.get("LEISAAC_PAN_SENSITIVITY",
                           os.environ.get("LEISAAC_KEY_PAN_SCALE", "1.0")))
        self.rot_sensitivity = 0.15 * sensitivity

        self._create_key_bindings()

        # 每条臂一个增量缓冲；**只累加到当前激活的臂**，另一条保持全 0（= 保持当前位姿）
        self._delta = {"left": np.zeros(_ARM_DIM), "right": np.zeros(_ARM_DIM)}
        #: key → 它被按下时作用在哪条臂。**必须记**：否则"按住 W → 按 T 切臂 → 松开 W"
        #: 会把减量算到新臂上，把那条臂拽走。
        self._pressed: dict[str, str] = {}
        #: key → 已经"按住"了多少个控制步。用来兜住**丢失的松开事件**：鼠标点一下终端去按
        #: 热键、切窗口、系统弹窗，都会让 keyup 送不到仿真窗口，于是 `_delta` 里那个增量
        #: 永远减不掉 —— 表现就是"没人按键，胳膊自己一直转"。
        self._held_frames: dict[str, int] = {}
        #: 超过这么多帧（30 Hz 下 90 帧 = 3 秒）就认定松开事件丢了，自动减掉
        self._max_hold_frames = int(os.environ.get("LEISAAC_KEY_MAX_HOLD", "90"))
        self._dropped_holds = 0

        # 每条臂各自的 articulation 与末端 body 下标（`_convert_delta_from_frame` 要按臂传）
        self._arms: dict[str, tuple[object, int]] = {}
        #: 夹爪关节下标（锁存要读它当前角度判断"闭不动了"）
        self._jaw_idx: dict[str, int] = {}
        for side, entity in self.ARM_ENTITIES.items():
            try:
                asset = self.env.scene[entity]
            except KeyError as exc:
                raise KeyError(
                    f"场景里找不到 '{entity}' —— 本设备只能用在**双臂**任务上"
                    f"（单臂任务请用 --teleop_device keyboard）。可用实体: "
                    f"{list(self.env.scene.keys())}"
                ) from exc
            body_idxs, _ = asset.find_bodies("gripper")
            self._arms[side] = (asset, body_idxs[0])
            jaw_ids, _ = asset.find_joints("gripper")
            self._jaw_idx[side] = jaw_ids[0]

        # 闭爪锁存：按一下 O 就持续夹紧（松手也夹住），按 U 才松开。
        # 关掉：`export LEISAAC_GRIP_LATCH=0`
        # 未被选中的那条臂"锁住不动"：增量动作的 target = 当前位姿 + 动作，
        # 动作给 0 时 PD 误差恒为 0 → 那条臂等于**完全泄力**，一抬箱子就被拽塌。
        # 这里每帧给它一个"往冻结位姿回"的修正量，让它保持有劲。
        self._hold_enabled = os.environ.get("LEISAAC_HOLD_INACTIVE", "1") != "0"
        self._hold_gain = float(os.environ.get("LEISAAC_HOLD_GAIN", "0.35"))
        self._hold_pos = {"left": None, "right": None}   # (pos_w, quat_w, pan_rad)
        # 搬箱"辅助抓取"请求：主循环看到 True 就把两臂自动摆到抓取姿势并闭爪
        self.assist_requested = False

        self._grip = GripperLatch(
            enabled=os.environ.get("LEISAAC_GRIP_LATCH", "1") != "0",
            # 夹紧预压（rad）：实测力矩 ≈ 2×17.8×preload，0.02 ≈ 0.7 N·m。
            # 嫌夹得太紧/香蕉被挤出去就调小；还打滑就调大。采集中可用 `-`/`=` 实时调。
            # 例：`export LEISAAC_GRIP_PRELOAD=0.015`
            preload=float(os.environ.get("LEISAAC_GRIP_PRELOAD", "0.02")),
            # 闭合速度（rad/步）：越小越慢、越不容易撞进去穿模
            close_step=float(os.environ.get("LEISAAC_GRIP_CLOSE_STEP", "0.05")),
        )

        self._active_side = start_side
        print(
            f"[bi-keyboard] 双臂键盘遥操已就绪：当前控制 **{self._active_side}** 臂"
            f"（按 T 切换；按 B 开始，R 重置本集，N 标记成功）"
        )
        if self._grip.enabled:
            print("[grip-latch] 闭爪锁存已开启：按一下 O 就一直是夹紧状态，按 U 才松开")

    # ── 控制说明表 ────────────────────────────────────────────────────────────
    def _add_device_control_description(self):
        """注意：本方法是在 `Device.__init__` 里被调用的（早于子类初始化），
        所以只能加**静态**行，不能读 self._active_side 之类还没设好的属性。"""
        self._display_controls_table.add_row(["W", "forward"])
        self._display_controls_table.add_row(["S", "backward"])
        self._display_controls_table.add_row(["A", "left (shoulder_pan)"])
        self._display_controls_table.add_row(["D", "right (shoulder_pan)"])
        self._display_controls_table.add_row(["F", "assist grasp (crate): auto pose + close"])
        self._display_controls_table.add_row(["Q", "up"])
        self._display_controls_table.add_row(["E", "down"])
        self._display_controls_table.add_row(["J", "rotate_left"])
        self._display_controls_table.add_row(["L", "rotate_right"])
        self._display_controls_table.add_row(["K", "rotate_up"])
        self._display_controls_table.add_row(["I", "rotate_down"])
        self._display_controls_table.add_row(["U", "gripper_open (releases the latch)"])
        self._display_controls_table.add_row(["O", "gripper_close (latched: keeps squeezing)"])
        self._display_controls_table.add_row(["- / =", "grip force down / up (live)"])
        self._display_controls_table.add_row(["0", "release ALL keys (if one gets stuck)"])
        self._display_controls_table.add_row(["==========", "=========="])
        self._display_controls_table.add_row(["T", "switch LEFT / RIGHT arm"])

    # ── 状态读出 ──────────────────────────────────────────────────────────────
    @property
    def active_side(self) -> str:
        return self._active_side

    # ── 未选中臂的"锁住" ──────────────────────────────────────────────────
    def _arm_joint_idx(self, asset, name: str = "shoulder_pan") -> int:
        idx = getattr(self, "_pan_idx", {})
        key = id(asset)
        if key not in idx:
            idx[key] = asset.find_joints(name)[0][0]
            self._pan_idx = idx
        return idx[key]

    def _snapshot_hold(self, side: str) -> None:
        """把该臂当前末端位姿记成"冻结位姿"，之后它要一直待在这儿。"""
        asset, body_idx = self._arms[side]
        pos = asset.data.body_pos_w[:, body_idx]
        quat = asset.data.body_quat_w[:, body_idx]
        pos = pos.torch if hasattr(pos, "torch") else pos
        quat = quat.torch if hasattr(quat, "torch") else quat
        pan = asset.data.joint_pos[:, self._arm_joint_idx(asset)]
        pan = pan.torch if hasattr(pan, "torch") else pan
        self._hold_pos[side] = (
            pos[0].detach().clone(),
            quat[0].detach().clone(),
            pan[0].detach().clone(),
        )

    def _hold_delta(self, side: str) -> "np.ndarray | None":
        """算出"回到冻结位姿"的增量（基座系，与 `_convert_delta_from_frame` 的输出同尺度）。"""
        if not self._hold_enabled:
            return None
        st = self._hold_pos.get(side)
        if st is None:
            # 首次用到这条臂时就地冻结（开局两条臂都能被锁住，不必先切一次臂）
            self._snapshot_hold(side)
            st = self._hold_pos.get(side)
            if st is None:
                return None
        import torch
        from isaaclab.utils import math as math_utils

        tgt_pos, tgt_quat, tgt_pan = st
        asset, body_idx = self._arms[side]
        cur_pos = asset.data.body_pos_w[:, body_idx]
        cur_quat = asset.data.body_quat_w[:, body_idx]
        cur_pan = asset.data.joint_pos[:, self._arm_joint_idx(asset)]
        cur_pos = cur_pos.torch if hasattr(cur_pos, "torch") else cur_pos
        cur_quat = cur_quat.torch if hasattr(cur_quat, "torch") else cur_quat
        cur_pan = cur_pan.torch if hasattr(cur_pan, "torch") else cur_pan

        # 位置误差（世界系；SO101 基座朝向为单位四元数，基座系≈世界系）
        dpos = (tgt_pos - cur_pos[0]) * self._hold_gain
        # 姿态误差：q_err = q_tgt * conj(q_cur)，取旋转向量
        q_err = math_utils.quat_mul(tgt_quat.unsqueeze(0), math_utils.quat_conjugate(cur_quat))[0]
        # 保证 w>=0，避免走"长路径"
        if float(q_err[3]) < 0.0:
            q_err = -q_err
        rot = math_utils.axis_angle_from_quat(q_err.unsqueeze(0))[0] * self._hold_gain
        # 肩转误差要走最短路径
        dpan = float(tgt_pan - cur_pan[0])
        dpan = (dpan + np.pi) % (2.0 * np.pi) - np.pi
        dpan *= self._hold_gain

        out = np.zeros(8, dtype=np.float32)
        out[0:3] = np.clip(dpos.detach().cpu().numpy(), -0.05, 0.05)
        out[3:6] = np.clip(rot.detach().cpu().numpy(), -0.20, 0.20)
        out[6] = float(np.clip(dpan, -0.30, 0.30))
        return out

    def get_device_state(self):
        """返回 16 维增量 [左臂 8, 右臂 8]（各臂已从 gripper 系转到该臂基座系）。"""
        left_asset, left_idx = self._arms["left"]
        right_asset, right_idx = self._arms["right"]
        left = self._convert_delta_from_frame(self._delta["left"].copy(), left_asset, left_idx)
        self._tick_held_keys()
        right = self._convert_delta_from_frame(self._delta["right"].copy(), right_asset, right_idx)
        # 闭爪锁存的增量是"每步现算"的（要看夹爪当前角度），所以放在坐标系转换之后、
        # 直接叠加到每臂第 7 维上（`_convert_delta_from_frame` 对 6: 维是原样透传）。
        # 未选中的那条臂：锁住不动（否则动作=0 → PD 误差=0 → 完全泄力）
        for side, asset in (("left", left_asset), ("right", right_asset)):
            if side == self._active_side:
                continue
            held = self._hold_delta(side)
            if held is not None:
                if side == "left":
                    left = held
                else:
                    right = held

        for side, vec, asset in (("left", left, left_asset), ("right", right, right_asset)):
            g = self._grip.step(side, _read_joint_angle(asset, self._jaw_idx[side]))
            if g != 0.0:
                vec[7] += g
        return np.concatenate([left, right])

    def _tick_held_keys(self):
        """把"按住太久的键"当成已松开 —— 兜住丢失的 keyup 事件。

        为什么必须有：数采时热键（`->` 保存 / `<-` 丢弃）在**终端**里按，你一点终端，
        仿真窗口就失去焦点，`D` 的 keyup 送不到仿真 → `_delta` 里永远留着 +0.15 →
        之后每一帧右臂肩关节都转 0.15 rad，看着就是"没人操作它自己转"。
        """
        if not self._pressed:
            return
        for name in list(self._pressed):
            n = self._held_frames.get(name, 0) + 1
            self._held_frames[name] = n
            if n > self._max_hold_frames:
                side = self._pressed.pop(name)
                self._held_frames.pop(name, None)
                if name in self._INPUT_KEY_MAPPING:
                    self._delta[side] -= self._ACTION_DELTA_MAPPING[self._INPUT_KEY_MAPPING[name]]
                self._dropped_holds += 1
                carb.log_warn(
                    f"[bi-keyboard] 键 {name} 按住 {n} 帧还没收到松开事件 → 自动当作松开"
                    f"（第 {self._dropped_holds} 次；阈值 {self._max_hold_frames} 帧）"
                )

    def reset(self):
        self._delta["left"][:] = 0.0
        self._delta["right"][:] = 0.0
        self._pressed.clear()
        self._held_frames.clear()
        self._grip.clear()
        self._hold_pos["left"] = None
        self._hold_pos["right"] = None

    # ── 按键 ──────────────────────────────────────────────────────────────────
    def _toggle_side(self):
        prev = self._active_side
        self._active_side = "right" if self._active_side == "left" else "left"
        # 换下来的那条臂：把当前位姿记成"冻结位姿"，它要靠 hold 增量一直待在这儿
        try:
            self._snapshot_hold(prev)
            print(f"[bi-keyboard] {prev} 臂已锁定在当前位姿（保持力矩）", flush=True)
        except Exception as exc:  # 初始化未完成时忽略
            print(f"[bi-keyboard] 锁定 {prev} 臂失败：{exc}", flush=True)
        # 切臂时**不清零**已有缓冲：另一条臂的残留增量靠"松键减量"自然归零
        # （`_pressed` 记了每条 key 属于哪条臂，所以不会串到新臂上）。
        print(f"[bi-keyboard] 现在控制 **{self._active_side}** 臂")

    def _on_keyboard_event(self, event, *args, **kwargs):
        # 先交给基类：它负责 B（开始）/ R / N 以及注册的附加回调
        super()._on_keyboard_event(event, *args, **kwargs)

        name = _key_name(event)
        # R/N 会 `env.reset()` 把手臂写回初始位姿 —— 夹爪会被"掰开"，锁存状态必须清掉，
        # 否则重启一集后夹爪会自己慢慢闭合。
        if name in ("R", "N") and _key_event_kind(event) == "press":
            self._grip.clear()
        if _key_event_kind(event) == "press":
            if name == "T":
                self._toggle_side()
                return
            if name == "O" and self._grip.enabled:
                # 闭爪 = 锁存：不再需要一直按住，按下就进入"闭合→保持夹紧"
                self._grip.on_close(self._active_side)
                return
            if name == "U":
                # 开爪 = 解锁；同时照常立即张开（按住 U 会持续张开）
                self._grip.on_open(self._active_side)
            if name in ("F",):
                self.assist_requested = True
                print("[bi-keyboard] 已请求辅助抓取（F）→ 两臂将自动就位并闭爪", flush=True)
                return
            if name in ("0", "NUM_0", "NUMPAD_0"):
                # 应急"松开所有键"：万一某个键的 keyup 丢了、臂一直在飘，按一下就归零
                self._delta["left"][:] = 0.0
                self._delta["right"][:] = 0.0
                self._pressed.clear()
                self._held_frames.clear()
                print("[bi-keyboard] 已清空所有按键增量（松手兜底）")
                return
            if name in ("-", "MINUS") or name in ("=", "EQUAL", "+"):
                # 采集中实时调夹紧力（不用重启仿真）
                self._grip.adjust_preload(-0.005 if name in ("-", "MINUS") else 0.005)
                return
            if name in self._INPUT_KEY_MAPPING:
                side = self._active_side
                self._pressed[name] = side
                self._held_frames[name] = 0
                self._delta[side] += self._ACTION_DELTA_MAPPING[self._INPUT_KEY_MAPPING[name]]

        elif _key_event_kind(event) == "release":
            # ★ 从"按下时的那条臂"上减，而不是从当前激活臂减
            self._held_frames.pop(name, None)
            side = self._pressed.pop(name, None)
            if side is not None and name in self._INPUT_KEY_MAPPING:
                self._delta[side] -= self._ACTION_DELTA_MAPPING[self._INPUT_KEY_MAPPING[name]]

    def _create_key_bindings(self):
        """与单臂 `SO101Keyboard` **逐行一致**，手感保持不变。"""
        self._ACTION_DELTA_MAPPING = {
            "forward": np.asarray([0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * self.pos_sensitivity,
            "backward": np.asarray([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * self.pos_sensitivity,
            "left": np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]) * self.pan_sensitivity,
            "right": np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]) * self.pan_sensitivity,
            "up": np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * self.pos_sensitivity,
            "down": np.asarray([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * self.pos_sensitivity,
            "rotate_up": np.asarray([0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0]) * self.rot_sensitivity,
            "rotate_down": np.asarray([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]) * self.rot_sensitivity,
            "rotate_left": np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]) * self.rot_sensitivity,
            "rotate_right": np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0]) * self.rot_sensitivity,
            "gripper_open": np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]) * self.joint_sensitivity,
            "gripper_close": np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]) * self.joint_sensitivity,
        }
        self._INPUT_KEY_MAPPING = {
            "W": "forward",
            "S": "backward",
            "A": "left",
            "D": "right",
            "Q": "up",
            "E": "down",
            "K": "rotate_up",
            "I": "rotate_down",
            "J": "rotate_left",
            "L": "rotate_right",
            "U": "gripper_open",
            "O": "gripper_close",
        }
