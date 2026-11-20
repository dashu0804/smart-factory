"""验证机器人出生位姿抖动：连续 reset 若干次，打印右臂基座世界坐标的极差。

用法：
  cd ~/leisaac && LEISAAC_ROBOT_JITTER_MM=10 LEISAAC_ROBOT_JITTER_YAW=1.0 \
      python.sh tools/check_jitter.py
"""
import os

import numpy as np

from isaaclab.app import AppLauncher

_p = __import__("argparse").ArgumentParser()
_p.add_argument("--task", type=str, default="LeIsaac-SmartFactory-v0")
_p.add_argument("--resets", type=int, default=6)
AppLauncher.add_app_launcher_args(_p)
_a = _p.parse_args([])
_a.enable_cameras = True    # 本机不加相机反而会在渲染初始化处报错
_a.headless = True
app = AppLauncher(_a).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import leisaac  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "LeIsaac-SmartFactory-v0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
cfg.use_teleop_device("bi-keyboard")
cfg.seed = 0
cfg.recorders = None
env = gym.make(TASK, cfg=cfg).unwrapped

mm = float(os.environ.get("LEISAAC_ROBOT_JITTER_MM", "0"))
yaw = float(os.environ.get("LEISAAC_ROBOT_JITTER_YAW", "0"))
print(f"[jitter] 配置 ±{mm:.1f} mm ／ ±{yaw:.1f}°", flush=True)

pos = []
for i in range(_a.resets):
    env.reset()
    for _ in range(3):
        env.step(torch.zeros(1, 16, device=env.device))
    p = env.scene["right_arm"].data.root_pos_w[0].cpu().numpy()
    pos.append(p)
    print(f"  reset#{i+1} 右臂基座 = ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})", flush=True)

arr = np.array(pos)
span = arr.max(0) - arr.min(0)
print(f"\n[jitter] x 极差 {span[0]*1000:.1f} mm ｜ y 极差 {span[1]*1000:.1f} mm", flush=True)
ok = span[0] < 1e-6 and span[1] < 1e-6
print(f"[jitter] 结论：{'❌ 抖动未生效（每次 reset 位姿完全相同）' if ok else '✅ 抖动已生效'}", flush=True)
app.close()
