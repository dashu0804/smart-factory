#!/usr/bin/env python3
"""验证搬箱作业位（--start_at crate）可开工：起环境 → 摆到该位 → 跑 60 帧 → 看两臂/盒子的状态。"""
import math
import sys

import gymnasium as gym
import torch
from isaaclab.app import AppLauncher

sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")

app = AppLauncher(vars(type("A", (), {"headless": True, "enable_cameras": True})())).app

import leisaac  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.chassis import ChassisController  # noqa: E402
from leisaac.assets.scenes.smart_factory_layout import WORK_ZONES  # noqa: E402

TASK = "LeIsaac-SmartFactory-v0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
cfg.use_teleop_device("bi-keyboard")
cfg.seed = 0
cfg.recorders = None
env = gym.make(TASK, cfg=cfg).unwrapped
ch = ChassisController(env)
env.reset()

x, y, yaw = WORK_ZONES["crate"]
ch.set_pose(x, y, yaw)
print(f"[zone] 摆到 crate 位 ({x:.2f}, {y:.2f}, {math.degrees(yaw):.1f}°)", flush=True)

for _ in range(60):
    env.step(torch.zeros(1, 16, device=env.device))

crate = env.scene["crate"].data.root_pos_w[0].cpu().numpy()
la = env.scene["left_arm"].data.root_pos_w[0].cpu().numpy()
ra = env.scene["right_arm"].data.root_pos_w[0].cpu().numpy()
print(f"[zone] 收纳盒 {crate.round(4)}", flush=True)
print(f"[zone] 左臂基座 {la.round(4)}  右臂基座 {ra.round(4)}", flush=True)
for name, base in (("左", la), ("右", ra)):
    d = float(((crate[:2] - base[:2]) ** 2).sum() ** 0.5)
    print(f"[zone] {name}臂基座 → 盒中心 平面距离 {d:.3f} m（臂展上限 0.389）", flush=True)
bad = [k for k in ("crate", "banana", "eggplant") if not torch.isfinite(env.scene[k].data.root_pos_w).all()]
print(f"[zone] 数值异常物体: {bad or '无'}", flush=True)
app.close()
