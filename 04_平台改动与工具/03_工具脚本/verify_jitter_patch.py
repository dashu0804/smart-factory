"""验证补丁机制：env.reset() → chassis.set_pose(抖动后) → chassis.apply_pose() 之后，
机器人是否真的停在抖动后的位姿上（而不是被 apply_pose 拉回固定作业位）。

用法（无头，约 60 秒）：
  cd ~/leisaac
  DISPLAY=:0 LEISAAC_JITTER_MM=20 LEISAAC_JITTER_YAW=2.0 LEISAAC_LAYOUT_SEED=20261119 \
    ~/isaac-sim-6.0.1/python.sh tools/verify_jitter_patch.py
"""
import math
import os

from isaaclab.app import AppLauncher

import argparse  # noqa: E402

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import leisaac  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.chassis import ChassisController  # noqa: E402

TASK = "LeIsaac-SmartFactory-v0"
START_X, START_Y, START_YAW = 2.70, 0.80, math.pi

JITTER_MM = float(os.environ.get("LEISAAC_JITTER_MM", "0"))
JITTER_YAW_DEG = float(os.environ.get("LEISAAC_JITTER_YAW", "0"))
SEED = int(os.environ.get("LEISAAC_LAYOUT_SEED", "0"))

cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
cfg.use_teleop_device("bi-keyboard")
cfg.seed = 0
cfg.episode_length_s = 1e6
cfg.recorders = None
for name in ("time_out", "success"):
    if hasattr(cfg.terminations, name):
        setattr(cfg.terminations, name, None)

env = gym.make(TASK, cfg=cfg).unwrapped
chassis = ChassisController(env)

print(f"[verify] JITTER_MM={JITTER_MM} JITTER_YAW_DEG={JITTER_YAW_DEG} SEED={SEED}", flush=True)
rng = np.random.default_rng(SEED)
rows = []
for i in range(4):
    env.reset()
    if JITTER_MM > 0.0 or JITTER_YAW_DEG > 0.0:
        dx, dy = rng.uniform(-JITTER_MM, JITTER_MM, size=2) / 1000.0
        dyaw = math.radians(rng.uniform(-JITTER_YAW_DEG, JITTER_YAW_DEG))
    else:
        dx = dy = dyaw = 0.0
    chassis.set_pose(START_X + dx, START_Y + dy, START_YAW + dyaw)
    chassis.apply_pose()

    arm = env.scene["left_arm"]
    pos = arm.data.root_pos_w[0].cpu().numpy()
    quat = arm.data.root_quat_w[0].cpu().numpy()          # (w, x, y, z) in IsaacLab
    # ⚠️ IsaacLab 3.0 的 root_quat_w 是 XYZW，不是 WXYZ
    x, y, z, w = quat
    yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    rows.append((i, dx * 1000, dy * 1000, math.degrees(dyaw), pos, yaw))
    print(f"[verify] 第{i}次  目标抖动 dx={dx*1000:+6.1f}mm dy={dy*1000:+6.1f}mm dyaw={math.degrees(dyaw):+5.2f}°"
          f"  → 左臂根部位姿 ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.3f}) yaw={yaw:+.3f}°", flush=True)

# 判定
pos0 = rows[0][4]
spread = max(float(np.linalg.norm(r[4] - pos0)) for r in rows) * 1000
yaw_spread = max(abs(r[5] - rows[0][5]) for r in rows)
print(f"\n[verify] 位置跨度 {spread:.1f} mm，yaw 跨度 {yaw_spread:.3f}°", flush=True)
if JITTER_MM > 0.0 or JITTER_YAW_DEG > 0.0:
    ok = spread > 2.0 or yaw_spread > 0.1
    print("[verify] 结论：" + ("✅ 抖动生效（位姿随每条变化）" if ok
                              else "❌ 抖动被覆盖（位姿完全不变）"), flush=True)
else:
    ok = spread < 0.01 and yaw_spread < 0.001
    print("[verify] 结论：" + ("✅ 关闭时位姿恒定（默认行为未变）" if ok
                              else f"❌ 关闭时位姿仍在变（{spread:.3f} mm）"), flush=True)
app.close()
