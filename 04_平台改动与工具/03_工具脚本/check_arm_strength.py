"""量化"机械臂是否没力气"：① 打印执行器力矩/刚度 ② 松手 3 秒测下坠 ③ 夹住茄子抬起看是否滑脱。

用法：cd ~/leisaac && LEISAAC_GRASP_FRICTION=2 python.sh tools/check_arm_strength.py
"""
import math

from isaaclab.app import AppLauncher

_p = __import__("argparse").ArgumentParser()
_p.add_argument("--task", type=str, default="LeIsaac-SmartFactory-v0")
AppLauncher.add_app_launcher_args(_p)
_args = _p.parse_args([])
_args.enable_cameras = True
_args.headless = True
app = AppLauncher(_args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import leisaac  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.chassis import ChassisController  # noqa: E402

TASK = "LeIsaac-SmartFactory-v0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
cfg.use_teleop_device("bi-keyboard")
cfg.recorders = None          # 关键：不清空会去找 policy 观测组而报 KeyError
env = gym.make(TASK, cfg=cfg).unwrapped
env.reset()
chassis = ChassisController(env)
chassis.set_pose(2.70, 0.85, math.pi)
chassis.apply_pose()

left = env.scene["left_arm"]
print("\n[执行器配置] left_arm")
for name, act in left.actuators.items():
    c = act.cfg
    keys = [k for k in vars(c) if any(w in k for w in ("effort", "stiffness", "damping", "velocity"))]
    print(f"  {name}:")
    for k in keys:
        print(f"    {k} = {getattr(c, k)}")

zero = torch.zeros(1, 16, device=env.device)


def step(n=1, a=None):
    for _ in range(n):
        env.step(zero if a is None else a)


def ee_z():
    i = len(left.data.body_names) - 1
    return float(left.data.body_pos_w[0, i, 2].cpu())


step(60)  # 稳定
z0 = ee_z()
print(f"\n[下坠测试] 松手前末端 z = {z0:.4f} m")
step(90)  # 3 秒（30 Hz）
z1 = ee_z()
print(f"  松手 3 秒后 z = {z1:.4f} m  →  下坠 {(z0-z1)*100:.2f} cm（{(z0-z1)*100/3:.2f} cm/s）")

# 夹爪闭合速度
grip_idx = 5
gp0 = float(left.data.joint_pos[0, grip_idx].cpu())
a = torch.zeros(1, 16, device=env.device)
for _ in range(60):
    a[0, 7] = -0.05  # gripper_close
    env.step(a)
gp1 = float(left.data.joint_pos[0, grip_idx].cpu())
print(f"\n[夹爪] 空载闭合 2 秒：{math.degrees(gp0):.1f}° → {math.degrees(gp1):.1f}°"
      f"（速度 {abs(math.degrees(gp1-gp0))/2:.0f} °/s）")
app.close()
