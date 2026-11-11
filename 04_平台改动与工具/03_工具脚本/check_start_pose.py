"""作业位体检：对比 y=0.85（旧的）与 y=0.95（新的）时，左右臂到各货物的距离。

用法：
  cd ~/leisaac && ~/isaac-sim-6.0.1/python.sh -c "exec(open('/home/y7000/check_start_pose.py').read())"
"""
import argparse
import math

from isaaclab.app import AppLauncher

_p = argparse.ArgumentParser()
_p.add_argument("--task", type=str, default="LeIsaac-SmartFactory-v0")
AppLauncher.add_app_launcher_args(_p)
_a = _p.parse_args([])
_a.enable_cameras = True
_a.headless = True
app = AppLauncher(_a).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import leisaac  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.chassis import ChassisController  # noqa: E402

TASK = "LeIsaac-SmartFactory-v0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
env = gym.make(TASK, cfg=cfg).unwrapped
env.reset()
chassis = ChassisController(env)
chassis.apply_pose()

left, right = env.scene["left_arm"], env.scene["right_arm"]
li, ri = len(left.data.body_names) - 1, len(right.data.body_names) - 1

z = torch.zeros(1, len(left.joint_names), dtype=torch.float32, device="cuda:0")
left.write_joint_state_to_sim(z, z)
right.write_joint_state_to_sim(z, z)


def step(n=3):
    for _ in range(n):
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)


def wpos(e):
    return e.data.root_pos_w[0].cpu().numpy()


step(5)
egg, banana, crate = wpos(env.scene["eggplant"]), wpos(env.scene["banana"]), wpos(env.scene["crate"])
print(f"\n[obj] 茄子={np.round(egg, 3)} 香蕉={np.round(banana, 3)} 收纳盒={np.round(crate, 3)}")

print("\n  start_y | 左→茄子 | 左→收纳盒 | 右→香蕉 | 右→收纳盒 | 右→盒子沿口")
print("  --------+---------+-----------+---------+-----------+------------")
for y in (0.85, 0.95):
    chassis.set_pose(2.70, y, math.pi)
    step(3)
    le = left.data.body_pos_w[0, li].cpu().numpy()
    re = right.data.body_pos_w[0, ri].cpu().numpy()
    rim = np.array([crate[0] - 0.10, crate[1], crate[2]])
    print(
        f"   {y:5.2f}  |  {np.linalg.norm(le - egg):5.3f}  |   {np.linalg.norm(le - crate):5.3f}   "
        f"|  {np.linalg.norm(re - banana):5.3f}  |   {np.linalg.norm(re - crate):5.3f}   "
        f"|   {np.linalg.norm(re - rim):5.3f}"
    )
print("\n[note] 单臂最大可达半径 ≈ 0.389 m（肩→夹爪）")
print("[done]")
