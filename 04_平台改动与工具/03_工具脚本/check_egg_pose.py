"""茄子作业位选点：对若干 y 值打印左右臂末端到茄子/香蕉/收纳盒的距离。

用法：cd ~/leisaac && python.sh tools/check_egg_pose.py
"""
import math

from isaaclab.app import AppLauncher

_p = __import__("argparse").ArgumentParser()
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
env = gym.make(TASK, cfg=parse_env_cfg(TASK, device="cuda:0", num_envs=1)).unwrapped
env.reset()
chassis = ChassisController(env)
chassis.apply_pose()

left, right = env.scene["left_arm"], env.scene["right_arm"]
li, ri = len(left.data.body_names) - 1, len(right.data.body_names) - 1
z = torch.zeros(1, len(left.joint_names), dtype=torch.float32, device="cuda:0")


def step(n=3):
    for _ in range(n):
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)


def wpos(e):
    return e.data.root_pos_w[0].cpu().numpy()


left.write_joint_state_to_sim(z, z)
right.write_joint_state_to_sim(z, z)
step(5)
egg, banana, crate = wpos(env.scene["eggplant"]), wpos(env.scene["banana"]), wpos(env.scene["crate"])
print(f"\n[obj] 茄子={np.round(egg,3).tolist()} 香蕉={np.round(banana,3).tolist()} 收纳盒={np.round(crate,3).tolist()}")
print("\n   y   | 左→茄子 | 左→收纳盒 | 左→盒沿 | 右→香蕉 | 右→收纳盒")
print("  -----+---------+-----------+---------+---------+-----------")
for y in (0.55, 0.65, 0.75, 0.85, 0.95):
    chassis.set_pose(2.70, y, math.pi)
    step(3)
    le = left.data.body_pos_w[0, li].cpu().numpy()
    re = right.data.body_pos_w[0, ri].cpu().numpy()
    rim = np.array([crate[0] - 0.10, crate[1], crate[2]])
    print(f"  {y:4.2f} |  {np.linalg.norm(le-egg):5.3f}  |   {np.linalg.norm(le-crate):5.3f}   "
          f"|  {np.linalg.norm(le-rim):5.3f}  |  {np.linalg.norm(re-banana):5.3f}  |   {np.linalg.norm(re-crate):5.3f}")
print("\n[note] 臂展上限 ≈ 0.389 m；>0.35 视为偏紧")
app.close()
