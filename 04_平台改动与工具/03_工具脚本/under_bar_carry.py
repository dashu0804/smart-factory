#!/usr/bin/env python3
"""验证 c9 姿态（logs/under_bar_robust.log 最差 +26.2 mm）的重复性与"顶起后能否带走"。
步骤：到位 → 上顶 25° → 静置 20 帧 → 保持夹持、底盘以 0.06 m/s 后退 0.15 m → 看箱子是否跟随。
"""
import argparse, math, sys
import gymnasium as gym, numpy as np, torch
from isaaclab.app import AppLauncher
sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")
p = argparse.ArgumentParser()
p.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
p.add_argument("--trials", type=int, default=4)
p.add_argument("--back", type=float, default=0.15)
p.add_argument("--speed", type=float, default=0.06)
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.enable_cameras = True
simulation_app = AppLauncher(a).app
import leisaac  # noqa
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.utils.chassis import ChassisController
from leisaac.utils.sim_modes import ensure_observations
cfg = parse_env_cfg("LeIsaac-SmartFactory-v0", device="cuda:0", num_envs=1)
cfg.use_teleop_device("bi-keyboard"); ensure_observations(cfg)
cfg.seed = 0; cfg.episode_length_s = 1e6; cfg.recorders = None
env = gym.make("LeIsaac-SmartFactory-v0", cfg=cfg).unwrapped
ch = ChassisController(env); crate = env.scene["crate"]
arms = {"left": env.scene["left_arm"], "right": env.scene["right_arm"]}
ZL = np.array([-110, -100, -100, -95, -160, -10.0]); ZH = np.array([110, 100, 90, 95, 160, 100.0])
def adv(n=1):
    for _ in range(n):
        env.scene.write_data_to_sim(); env.sim.step(render=False); env.scene.update(dt=env.step_dt)
def set_targets(qmap):
    for s, q in qmap.items():
        t = torch.tensor(np.radians(np.clip(q, ZL, ZH)), dtype=torch.float32, device=env.device).unsqueeze(0)
        arms[s].set_joint_position_target(t)
def box(): return crate.data.root_pos_w[0].cpu().numpy().astype(float)
QL = np.array([6.0, 60.0, -20.0, -65.0, 90.0, -5.0])
QR = np.array([6.0, 60.0, -20.0, -65.0, -90.0, -5.0])
UP = {"left": np.concatenate([[QL[0]], [QL[1] + 25], [QL[2] - 12.5], QL[3:]]),
      "right": np.concatenate([[QR[0]], [QR[1] + 25], [QR[2] - 12.5], QR[3:]])}
rows = []
for t in range(a.trials):
    env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(40)
    b0 = box(); z0 = float(b0[2])
    for i in range(1, 41):
        f = i / 40.0
        set_targets({"left": QL * f, "right": QR * f}); adv(2)
    for k in range(1, 26):
        set_targets({"left": np.concatenate([[QL[0]], [QL[1] + k], [QL[2] - 0.5 * k], QL[3:]]),
                     "right": np.concatenate([[QR[0]], [QR[1] + k], [QR[2] - 0.5 * k], QR[3:]])})
        adv(3)
    z_up = float(box()[2]); adv(20); z_hold = float(box()[2])
    x_ch0 = ch.pose[0]
    n = int(a.back / (a.speed * env.step_dt))
    for _ in range(max(n, 10)):
        ch.step(a.speed, 0.0, 0.0, env.step_dt)
        set_targets(UP); adv(1)
    b1 = box(); x_ch1 = ch.pose[0]
    print(f"[t{t}] 顶起 {(z_up-z0)*1000:+7.1f}  静置 {(z_hold-z0)*1000:+7.1f} mm | 车退 {abs(x_ch1-x_ch0)*1000:5.1f} mm "
          f"→ 盒子 Δx {(b1[0]-b0[0])*1000:+7.1f} mm  z {(b1[2]-z0)*1000:+7.1f} mm", flush=True)
    rows.append(((z_hold - z0) * 1000, (b1[0] - b0[0]) * 1000, (b1[2] - z0) * 1000))
rows.sort(reverse=True)
print("\n===== 汇总 =====", flush=True)
for h, dx, dz in rows:
    print(f"静置抬升 {h:+7.1f} mm   带走位移 {dx:+7.1f} mm   末 z {dz:+7.1f} mm", flush=True)
print(f"[sum] 抬起>20mm {sum(1 for h,_,_ in rows if h>20)}/{len(rows)}；"
      f"同时带走>100mm {sum(1 for h,dx,dz in rows if h>20 and dx>100)}/{len(rows)}", flush=True)
env.close(); simulation_app.close()
