import os

import carb
import numpy as np

from ..device_base import Device, _key_event_kind, _key_name
from .gripper_latch import GripperLatch, _read_joint_angle


class SO101Keyboard(Device):
    """A keyboard controller for sending SE(3) commands as delta poses for so101 single arm.

    Key bindings:
        ============================== ================= =================
        Description                    Key               Key
        ============================== ================= =================
        Forward / Backward              W                 S
        Left / Right                    A                 D
        Up / Down                       Q                 E
        Rotate (Yaw) Left / Right       J                 L
        Rotate (Pitch) Up / Down        K                 I
        Gripper Open / Close            U                 O
        ============================== ================= =================

    """

    def __init__(self, env, sensitivity: float = 1.0):
        super().__init__(env, "keyboard")

        # store inputs
        self.pos_sensitivity = 0.01 * sensitivity
        self.joint_sensitivity = 0.15 * sensitivity
        # 仅“大臂左右”（shoulder_pan，A/D 键）的额外系数；1.0 = 与原行为完全一致
        self.pan_sensitivity = self.joint_sensitivity * float(
            os.environ.get("LEISAAC_PAN_SENSITIVITY", "1.0"))
        self.rot_sensitivity = 0.15 * sensitivity

        # bindings for keyboard to command
        self._create_key_bindings()

        # command buffers (dx, dy, dz, droll, dpitch, dyaw, d_shoulder_pan, d_gripper)
        self._delta_action = np.zeros(8)

        # initialize the target frame
        self.asset_name = "robot"
        self.robot_asset = self.env.scene[self.asset_name]

        self.target_frame = "gripper"
        body_idxs, _ = self.robot_asset.find_bodies(self.target_frame)
        self.target_frame_idx = body_idxs[0]

        # 闭爪锁存（按一下 O 持续夹紧、按 U 松开）；`LEISAAC_GRIP_LATCH=0` 可关掉
        jaw_ids, _ = self.robot_asset.find_joints("gripper")
        self._jaw_idx = jaw_ids[0]
        self._grip = GripperLatch(
            enabled=os.environ.get("LEISAAC_GRIP_LATCH", "1") != "0",
            # 0.02 rad ≈ 0.7 N·m（实测刚度 35.6）；太紧会穿模、打滑就调大
            preload=float(os.environ.get("LEISAAC_GRIP_PRELOAD", "0.02")),
            close_step=float(os.environ.get("LEISAAC_GRIP_CLOSE_STEP", "0.05")),
        )

    def _add_device_control_description(self):
        self._display_controls_table.add_row(["W", "forward"])
        self._display_controls_table.add_row(["S", "backward"])
        self._display_controls_table.add_row(["A", "left"])
        self._display_controls_table.add_row(["D", "right"])
        self._display_controls_table.add_row(["Q", "up"])
        self._display_controls_table.add_row(["E", "down"])
        self._display_controls_table.add_row(["J", "rotate_left"])
        self._display_controls_table.add_row(["L", "rotate_right"])
        self._display_controls_table.add_row(["K", "rotate_up"])
        self._display_controls_table.add_row(["I", "rotate_down"])
        self._display_controls_table.add_row(["U", "gripper_open (releases the latch)"])
        self._display_controls_table.add_row(["O", "gripper_close (latched: keeps squeezing)"])
        self._display_controls_table.add_row(["- / =", "grip force down / up (live)"])

    def get_device_state(self):
        delta = self._convert_delta_from_frame(self._delta_action.copy())
        g = self._grip.step("single", _read_joint_angle(self.robot_asset, self._jaw_idx))
        if g != 0.0:
            delta[7] += g
        return delta

    def reset(self):
        self._delta_action[:] = 0.0
        self._grip.clear()

    def _on_keyboard_event(self, event, *args, **kwargs):
        super()._on_keyboard_event(event, *args, **kwargs)
        # apply the command when pressed
        kind = _key_event_kind(event)
        name = _key_name(event)
        if name in ("R", "N") and kind == "press":
            self._grip.clear()   # R/N 会 env.reset() 把手臂写回初始位姿，锁存要清
        if kind == "press":
            if name == "O" and self._grip.enabled:
                # 闭爪 = 锁存：按一下就持续夹紧，不用一直按住
                self._grip.on_close("single")
                return
            if name == "U":
                # 开爪 = 解锁；同时照常立即张开
                self._grip.on_open("single")
            if name in ("-", "MINUS"):
                self._grip.adjust_preload(-0.005)   # 实时调夹紧力
                return
            if name in ("=", "EQUAL", "+"):
                self._grip.adjust_preload(0.005)
                return
            if name in self._INPUT_KEY_MAPPING.keys():
                self._delta_action += self._ACTION_DELTA_MAPPING[self._INPUT_KEY_MAPPING[name]]
        # remove the command when un-pressed
        if kind == "release":
            if name in self._INPUT_KEY_MAPPING.keys():
                self._delta_action -= self._ACTION_DELTA_MAPPING[self._INPUT_KEY_MAPPING[name]]

    def _create_key_bindings(self):
        """Creates default key binding.
        Based on target frame to control the delta action.
        """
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
