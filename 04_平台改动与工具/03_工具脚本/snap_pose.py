"""在指定底盘位姿下渲染三路相机并存图，用于确认茄子是否可抓。

用法：
  cd ~/leisaac && python.sh tools/snap_pose.py --x 2.70 --y 0.85 --yaw 3.1416 --out /tmp/snap_egg
"""
import argparse
import math
import os

from isaaclab.app import AppLauncher

_p = argparse.ArgumentParser()
_p.add_argument("--task", type=str, default="LeIsaac-SmartFactory-v0")
_p.add_argument("--x", type=float, default=2.70)
_p.add_argument("--y", type=float, default=0.85)
_p.add_argument("--yaw", type=float, default=math.pi)
_p.add_argument("--out", type=str, default="/tmp/snap")
AppLauncher.add_app_launcher_args(_p)
_a = _p.parse_args()
_a.enable_cameras = True
_a.headless = True
app = AppLauncher(_a).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import leisaac  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.chassis import ChassisController  # noqa: E402
from leisaac.utils.sim_modes import ensure_observations  # noqa: E402

TASK = "LeIsaac-SmartFactory-v0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
ensure_observations(cfg)
env = gym.make(TASK, cfg=cfg).unwrapped
env.reset()
chassis = ChassisController(env)
chassis.set_pose(_a.x, _a.y, _a.yaw)
chassis.apply_pose()

z = torch.zeros(1, len(env.scene["left_arm"].joint_names), dtype=torch.float32, device="cuda:0")
env.scene["left_arm"].write_joint_state_to_sim(z, z)
env.scene["right_arm"].write_joint_state_to_sim(z, z)
for _ in range(8):
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)

obs = env.observation_manager.compute()["policy"]
os.makedirs(_a.out, exist_ok=True)
for name in ("front", "left_wrist", "right_wrist"):
    if name not in obs:
        continue
    img = obs[name]
    if isinstance(img, torch.Tensor):
        img = img[0].cpu().numpy()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(os.path.join(_a.out, f"{name}.png"))
    print(f"[snap] {name} 已保存", flush=True)

for ent in ("eggplant", "banana", "crate"):
    if ent in env.scene.keys():
        p = env.scene[ent].data.root_pos_w[0].cpu().numpy()
        print(f"[obj] {ent} = {np.round(p, 3).tolist()}", flush=True)
print("[done]", flush=True)
app.close()
