"""运行时补丁：把「12 维关节键盘」接进现有框架，**不修改发布包任何文件**。

原理
----
原仿真脚本启动时会 `from ... import` 三个函数。我们在这些 import **发生之前**
把它们替换成包装版；原脚本照原样运行，只是多认一个设备名 `bi-joint-keyboard`。

被替换的函数
------------
1. leisaac.devices.action_process.init_action_cfg
   → 新设备用 JointPositionAction（12 维，与 bi-so101leader 相同的动作空间）
2. leisaac.devices.action_process.preprocess_device_action
   → 12 维绝对关节角直接透传
3. leisaac.utils.sim_modes.build_device
   → 新设备名 → BiJointKeyboard 实例
4. BiArmTaskEnvCfg.use_teleop_device
   → 新设备也关闭机械臂重力（与 bi-keyboard 一致，防止不按键时下塌）

回滚：删掉本目录即彻底恢复（发布包本来就没被改）。
"""

from __future__ import annotations

import torch

DEVICE_NAME = "bi-joint-keyboard"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

_PATCHED = False


def apply() -> None:
    """应用全部补丁（幂等）。"""
    global _PATCHED
    if _PATCHED:
        return

    import isaaclab.envs.mdp as mdp

    # ── ① init_action_cfg：新设备 → 12 维关节位置动作 ────────────────────────
    import leisaac.devices.action_process as action_process

    _orig_init_action_cfg = action_process.init_action_cfg

    def _init_action_cfg(action_cfg, device):
        if device == DEVICE_NAME:
            for side in ("left", "right"):
                setattr(
                    action_cfg,
                    f"{side}_arm_action",
                    mdp.JointPositionActionCfg(
                        asset_name=f"{side}_arm",
                        joint_names=list(ARM_JOINTS),
                        scale=1.0,
                    ),
                )
                setattr(
                    action_cfg,
                    f"{side}_gripper_action",
                    mdp.JointPositionActionCfg(
                        asset_name=f"{side}_arm",
                        joint_names=["gripper"],
                        scale=1.0,
                    ),
                )
            # 原函数对未知设备名会跳过所有 elif、只做「字段是否齐全」的校验
            return _orig_init_action_cfg(action_cfg, device)
        return _orig_init_action_cfg(action_cfg, device)

    action_process.init_action_cfg = _init_action_cfg

    # ── ② preprocess_device_action：12 维透传 ────────────────────────────────
    _orig_preprocess = action_process.preprocess_device_action

    _dim_printed = {"done": False}

    def _preprocess_device_action(action, teleop_device):
        if action.get("bi_joint_keyboard") is not None:
            joint_state = action["joint_state"]
            if not isinstance(joint_state, torch.Tensor):
                joint_state = torch.as_tensor(
                    joint_state,
                    device=teleop_device.env.device,
                    dtype=torch.float32,
                )
            joint_state = joint_state.to(device=teleop_device.env.device, dtype=torch.float32)
            processed = torch.zeros(
                teleop_device.env.num_envs, 12, device=teleop_device.env.device, dtype=torch.float32
            )
            processed[:, :] = joint_state.reshape(1, 12)
            if not _dim_printed["done"]:
                _dim_printed["done"] = True
                total = getattr(teleop_device.env.action_manager, "total_action_dim", "N/A")
                print(
                    f"[joint-patch] ✅ 动作维度 = {processed.shape[-1]}"
                    f"（action_manager.total_action_dim = {total}）"
                    f" ← 应为 12；关节值(rad) = {[round(float(v), 3) for v in joint_state.reshape(-1)[:12]]}",
                    flush=True,
                )
            return processed
        return _orig_preprocess(action, teleop_device)

    action_process.preprocess_device_action = _preprocess_device_action

    # ── ③ build_device：新设备名 → BiJointKeyboard ───────────────────────────
    import leisaac.utils.sim_modes as sim_modes

    _orig_build_device = sim_modes.build_device

    def _build_device(env, *, device, **kwargs):
        if device == DEVICE_NAME:
            import os
            import sys

            here = os.path.dirname(os.path.abspath(__file__))
            if here not in sys.path:
                sys.path.insert(0, here)
            from bi_joint_keyboard import BiJointKeyboard

            return BiJointKeyboard(
                env,
                sensitivity=kwargs.get("sensitivity", 1.0),
                start_side=kwargs.get("arm_side", "left"),
            )
        return _orig_build_device(env, device=device, **kwargs)

    sim_modes.build_device = _build_device

    # ── ④ use_teleop_device：新设备也关机械臂重力 ────────────────────────────
    from leisaac.tasks.template import bi_arm_env_cfg as _bi_arm_env_cfg

    _orig_use_teleop_device = _bi_arm_env_cfg.BiArmTaskEnvCfg.use_teleop_device

    def _use_teleop_device(self, teleop_device) -> None:
        _orig_use_teleop_device(self, teleop_device)
        if teleop_device == DEVICE_NAME:
            for side in ("left_arm", "right_arm"):
                arm_cfg = getattr(self.scene, side, None)
                if arm_cfg is not None and getattr(arm_cfg, "spawn", None) is not None:
                    arm_cfg.spawn.rigid_props.disable_gravity = True

    _bi_arm_env_cfg.BiArmTaskEnvCfg.use_teleop_device = _use_teleop_device

    # ★ 关键：bi_arm_env_cfg 用 `from ... import init_action_cfg, preprocess_device_action`
    #   把函数绑到了它自己的模块命名空间。如果它在本补丁之前就被 import 过（例如
    #   AppLauncher 初始化期间顺带导入），那么它手里还是**原函数**。
    #   这里显式重绑一遍，保证与补丁版本一致（无论导入先后顺序）。
    _bi_arm_env_cfg.init_action_cfg = _init_action_cfg
    _bi_arm_env_cfg.preprocess_device_action = _preprocess_device_action
    _ok = (
        _bi_arm_env_cfg.preprocess_device_action is _preprocess_device_action
        and _bi_arm_env_cfg.init_action_cfg is _init_action_cfg
    )
    print(f"[joint-patch] 模块重绑检查: {'OK' if _ok else 'FAILED'}", flush=True)

    # ── ⑤ 策略客户端：过滤"场景里有、但没进观测组"的相机（例如 'preview'）
    #    官方 TCPActPolicy 会遍历 env.scene.sensors 里所有 Camera，然后 obs_dict[key]，
    #    遇到没进观测组的相机直接 KeyError。这里在调用前滤掉。
    import leisaac.utils.sim_modes as _sim_modes

    if hasattr(_sim_modes, "TCPActPolicy"):
        _orig_get_action = _sim_modes.TCPActPolicy.get_action

        def _get_action(self, obs_dict):
            keys = getattr(self, "_camera_keys", None)
            if keys:
                self._camera_keys = [k for k in keys if k in obs_dict]
            # ★ 官方状态转换函数把输入当"度"，而仿真给的是弧度 —— 这里先转成度，
            #   与修正后的训练数据（转换脚本已 np.degrees）保持一致。
            #   可用 JOINT_STATE_IN_DEGREES=0 关闭（例如用官方原版数据集时）。
            import math
            import os as _os

            if _os.environ.get("JOINT_STATE_IN_DEGREES", "1") == "1":
                od = dict(obs_dict)
                for _k in ("left_joint_pos", "right_joint_pos"):
                    if _k in od:
                        try:
                            od[_k] = od[_k] * (180.0 / math.pi)
                        except Exception:  # noqa: BLE001
                            pass
                obs_dict = od
            return _orig_get_action(self, obs_dict)

        _sim_modes.TCPActPolicy.get_action = _get_action

    # ── ⑥ 录制器容错：某些观测项在策略模式下可能为 None（如未就绪的相机/目标项），
    #    官方 RecorderManager.add_to_episodes 会直接 value.clone() → AttributeError。
    #    这里跳过 None，其余照常记录。
    try:
        from isaaclab.managers.recorder_manager import RecorderManager

        _orig_add_to_episodes = RecorderManager.add_to_episodes

        def _add_to_episodes(self, key, value, env_ids=None):
            if value is None:
                return
            if env_ids is None:
                return _orig_add_to_episodes(self, key, value)
            return _orig_add_to_episodes(self, key, value, env_ids)

        RecorderManager.add_to_episodes = _add_to_episodes
    except Exception as _exc:  # noqa: BLE001
        print(f"[joint-patch] ⚠ recorder 容错补丁未生效: {_exc}")

    _PATCHED = True
    print(f"[joint-patch] 已接入设备 '{DEVICE_NAME}'（12 维关节键盘，发布包文件未修改）")
