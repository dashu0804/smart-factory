#!/usr/bin/env python3
"""针对搜索里唯一的好苗子（lift +20 mm、Δx +91.6 mm、倾角 11.2°）做参数细化：
   固定姿态 L[8,56,-22,-62,96] / R[8,56,-22,-62,-96]，扫额外出力与拖动距离，看倾角能否稳在 20° 内。
"""
import argparse, math, sys
import gymnasium as gym, numpy as np, torch
from isaaclab.app import AppLauncher
sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")
p = argparse.ArgumentParser()
p.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
p.add_argument("--dist", type=float, default=0.30)
p.add_argument("--speed", type=float, default=0.008)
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
def tilt():
    x, y, z, w = crate.data.root_quat_w[0].cpu().numpy().astype(float)
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))
QL = np.array([8.0, 56.0, -22.0, -62.0, 96.0, -5.0]); QR = np.array([8.0, 56.0, -22.0, -62.0, -96.0, -5.0])
for extra in (0.5, 1.0, 1.5, 2.0):
    for rep in range(2):
        env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(40)
        z0 = float(box()[2]); bx0 = float(box()[0]); x0 = ch.pose[0]
        for i in range(1, 41):
            f = i / 40.0
            set_targets({"left": QL * f, "right": QR * f}); adv(2)
        for k in range(1, 26):
            set_targets({"left": np.concatenate([[QL[0]], [QL[1] + k], [QL[2] - 0.5 * k], QL[3:]]),
                         "right": np.concatenate([[QR[0]], [QR[1] + k], [QR[2] - 0.5 * k], QR[3:]])})
            adv(3)
        lift = (float(box()[2]) - z0) * 1000
        QL2 = QL.copy(); QR2 = QR.copy()
        QL2[1] += 25 + extra; QL2[2] -= 12.5; QR2[1] += 25 + extra; QR2[2] -= 12.5
        n = int(a.dist / (a.speed * env.step_dt)); track = []
        for i in range(max(n, 10)):
            ch.step(a.speed, 0.0, 0.0, env.step_dt)
            set_targets({"left": QL2, "right": QR2}); adv(1)
            if (i + 1) % max(n // 3, 1) == 0:
                track.append(f"{(float(box()[0])-bx0)*1000:+.0f}/{(float(box()[2])-z0)*1000:+.0f}/{tilt():.0f}°")
        print(f"[e{extra:>3} r{rep}] lift {lift:+6.1f} | 车退 {abs(ch.pose[0]-x0)*1000:4.0f} mm | "
              f"轨迹(Δx/Δz/倾角) {' → '.join(track)}", flush=True)
env.close(); simulation_app.close()
