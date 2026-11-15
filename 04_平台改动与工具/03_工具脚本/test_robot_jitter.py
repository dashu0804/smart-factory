#!/usr/bin/env python3
"""验证"机器人出生位姿抖动"生效：连 reset 5 次，打印右臂基座的世界坐标变化。"""
import os
import sys

os.environ.setdefault("LEISAAC_ROBOT_JITTER_MM", "10")
os.environ.setdefault("LEISAAC_ROBOT_JITTER_YAW", "1.0")

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.app import AppLauncher  # noqa: E402

sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")

app = AppLauncher(vars(type("A", (), {"headless": True, "enable_cameras": False})())).app

import leisaac  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "LeIsaac-SmartFactory-v0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
cfg.use_teleop_device("bi-keyboard")
cfg.seed = 0
cfg.recorders = None
env = gym.make(TASK, cfg=cfg).unwrapped

for i in range(5):
    env.reset()
    for _ in range(3):
        env.step(torch.zeros(1, 16, device=env.device))
    p = env.scene["right_arm"].data.root_pos_w[0].cpu().numpy()
    print(f"reset#{i+1} 右臂基座 = ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})", flush=True)

app.close()
