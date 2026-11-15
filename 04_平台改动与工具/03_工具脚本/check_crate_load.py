#!/usr/bin/env python3
"""验证"搬箱数采"场景：盒里装着香蕉+茄子，摆到 crate 作业位，看它们是否稳稳落在盒内。

用法：
    LEISAAC_CRATE_LOADED=1 ~/isaac-sim-6.0.1/python.sh -c "exec(open('tools/check_crate_load.py').read())"
"""
import argparse
import math
import sys

import gymnasium as gym
import torch
from isaaclab.app import AppLauncher

sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")

parser = argparse.ArgumentParser()
parser.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = bool(args_cli.headless_flag)
app = AppLauncher(vars(args_cli)).app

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
print(f"[load] 摆到 crate 位 ({x:.2f}, {y:.2f}, {math.degrees(yaw):.1f}°)", flush=True)

for _ in range(120):  # 让货落稳
    env.step(torch.zeros(1, 16, device=env.device))

crate = env.scene["crate"].data.root_pos_w[0].cpu().numpy()
banana = env.scene["banana"].data.root_pos_w[0].cpu().numpy()
egg = env.scene["eggplant"].data.root_pos_w[0].cpu().numpy()
print(f"[load] 收纳盒   {crate.round(4)}", flush=True)
print(f"[load] 香蕉     {banana.round(4)}  (相对盒 dx={banana[0]-crate[0]:+.3f} dy={banana[1]-crate[1]:+.3f} dz={banana[2]-crate[2]:+.3f})", flush=True)
print(f"[load] 茄子     {egg.round(4)}  (相对盒 dx={egg[0]-crate[0]:+.3f} dy={egg[1]-crate[1]:+.3f} dz={egg[2]-crate[2]:+.3f})", flush=True)

# 判定：两个货都要在盒内、且高于盒底、盒子没翻
ok_h = abs(banana[2] - crate[2]) < 0.10 and abs(egg[2] - crate[2]) < 0.10
ok_xy = (abs(banana[0] - crate[0]) < 0.15 and abs(banana[1] - crate[1]) < 0.16
         and abs(egg[0] - crate[0]) < 0.15 and abs(egg[1] - crate[1]) < 0.16)
upright = abs(crate[2] - 0.66) < 0.03
print(f"[load] 结果：货在盒内={ok_xy}  高度合理={ok_h}  盒子平稳={upright} → {'PASS' if (ok_xy and ok_h and upright) else 'FAIL'}", flush=True)
app.close()
