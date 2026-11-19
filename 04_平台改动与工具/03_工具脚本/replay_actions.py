"""动作回放验证：把示范里录制的 16 维动作原样喂给环境，看茄子是否被抓起。

用于区分两种可能：
  A) 环境/动作接口与采集时不同 → 回放也会失败
  B) 环境正常，问题在策略闭环 → 回放应当能抓起茄子

用法：cd ~/leisaac && python.sh tools/replay_actions.py --demo demo_60
"""
import argparse
import math

from isaaclab.app import AppLauncher

_p = argparse.ArgumentParser()
_p.add_argument("--task", type=str, default="LeIsaac-SmartFactory-v0")
_p.add_argument("--hdf5", type=str, default="datasets/egg_pick_3.hdf5")
_p.add_argument("--demo", type=str, default="demo_60")
_p.add_argument("--x", type=float, default=2.70)
_p.add_argument("--y", type=float, default=0.75)
_p.add_argument("--yaw", type=float, default=math.pi)
AppLauncher.add_app_launcher_args(_p)
_a = _p.parse_args()
_a.enable_cameras = True
_a.headless = True
app = AppLauncher(_a).app

import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import leisaac  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.chassis import ChassisController  # noqa: E402
from leisaac.utils.sim_modes import ensure_observations  # noqa: E402

TASK = "LeIsaac-SmartFactory-v0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
cfg.use_teleop_device("bi-keyboard")
ensure_observations(cfg)
cfg.seed = 0
cfg.episode_length_s = 1e6
cfg.recorders = None
for name in ("time_out", "success"):
    if hasattr(cfg.terminations, name):
        setattr(cfg.terminations, name, None)

env = gym.make(TASK, cfg=cfg).unwrapped
chassis = ChassisController(env)

with h5py.File(_a.hdf5, "r") as f:
    acts = f[f"data/{_a.demo}/obs/actions"][:]

obs, _ = env.reset()
chassis.set_pose(_a.x, _a.y, _a.yaw)
chassis.apply_pose()
for _ in range(3):
    env.step(torch.zeros(1, 16, device=env.device))

eg0 = env.scene["eggplant"].data.root_pos_w[0].cpu().numpy()
print(f"[replay] {_a.demo} 共 {len(acts)} 帧 ｜ 茄子起点 {np.round(eg0,3).tolist()}", flush=True)

peak = eg0[2]
for i, a in enumerate(acts):
    t = torch.from_numpy(np.asarray(a, dtype=np.float32)).unsqueeze(0).to(env.device)
    env.step(t)
    p = env.scene["eggplant"].data.root_pos_w[0].cpu().numpy()
    peak = max(peak, float(p[2]))
    if i % 100 == 0:
        print(f"  step {i:4d} 茄子={np.round(p,3).tolist()}  峰值z={peak:.3f}", flush=True)

eg = env.scene["eggplant"].data.root_pos_w[0].cpu().numpy()
print(f"\n[replay] 终点 {np.round(eg,3).tolist()}  峰值 z={peak:.3f}  "
      f"抬起 {(peak-eg0[2])*100:.1f} cm", flush=True)
print("[replay] 结论：" + ("✅ 回放成功抓起（环境正常，问题在策略闭环）"
                          if peak - eg0[2] > 0.05 else "❌ 回放也抓不起（环境/接口与采集时不同）"), flush=True)
app.close()
