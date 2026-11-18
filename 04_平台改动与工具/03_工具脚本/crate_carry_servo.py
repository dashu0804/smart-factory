#!/usr/bin/env python3
"""搬箱：顶起后带**高度闭环**的低速搬运。

与 crate_carry_push.py 的差别：每 5 帧读一次箱子高度，用 shoulder_lift 目标做比例修正，
把箱子稳定在"顶起后 +25 mm"处，避免持续出力把箱子一路撬高。同时记录倾角。
"""
import argparse, math, sys
import gymnasium as gym, numpy as np, torch
from isaaclab.app import AppLauncher
sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")
p = argparse.ArgumentParser()
p.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
p.add_argument("--trials", type=int, default=3)
p.add_argument("--speed", type=float, default=0.01)
p.add_argument("--dist", type=float, default=0.15)
p.add_argument("--target", type=float, default=25.0, help="目标抬升高度 mm")
p.add_argument("--kp", type=float, default=6.0, help="高度误差 → 肩角修正 的增益")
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
    up2 = 1 - 2 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(up2, -1, 1))))
QL = np.array([6.0, 60.0, -20.0, -65.0, 90.0, -5.0]); QR = np.array([6.0, 60.0, -20.0, -65.0, -90.0, -5.0])
rng = np.random.default_rng(9); rows = []
for t in range(a.trials):
    lifted = False
    for attempt in range(6):
        env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(40)
        b0 = box(); z0 = float(b0[2]); bx0 = float(b0[0]); x0 = ch.pose[0]
        ql = QL.copy(); qr = QR.copy()
        if attempt:
            ql[:5] += rng.uniform(-2.5, 2.5, 5); qr[:5] += rng.uniform(-2.5, 2.5, 5)
        for i in range(1, 41):
            f = i / 40.0
            set_targets({"left": ql * f, "right": qr * f}); adv(2)
        for k in range(1, 26):
            set_targets({"left": np.concatenate([[ql[0]], [ql[1] + k], [ql[2] - 0.5 * k], ql[3:]]),
                         "right": np.concatenate([[qr[0]], [qr[1] + k], [qr[2] - 0.5 * k], qr[3:]])})
            adv(3)
        if float(box()[2]) - z0 > 0.010:
            lifted = True; break
    if not lifted:
        print(f"[t{t}] 6 次都没顶起来", flush=True); rows.append((0, 0, 0, 0)); continue
    z_lift = float(box()[2]) - z0; t_lift = tilt()
    up = 25.0                        # 当前肩角偏移（相对顶起姿态）
    z_tgt = z0 + a.target / 1000.0
    n = int(a.dist / (a.speed * env.step_dt)); marks = []
    for i in range(max(n, 10)):
        if i % 5 == 0:               # 高度闭环
            err = float(box()[2]) - z_tgt          # >0 太高
            up += -a.kp * err * 5                  # 每 5 帧修正一次
            up = float(np.clip(up, 15.0, 32.0))
            set_targets({"left": np.concatenate([[ql[0]], [ql[1] + up], [ql[2] - 0.5 * up], ql[3:]]),
                         "right": np.concatenate([[qr[0]], [qr[1] + up], [qr[2] - 0.5 * up], qr[3:]])})
        ch.step(a.speed, 0.0, 0.0, env.step_dt); adv(1)
        if (i + 1) % max(n // 3, 1) == 0:
            marks.append(f"{abs(ch.pose[0]-x0)*1000:.0f}mm→{(float(box()[0])-bx0)*1000:+.0f}/{(float(box()[2])-z0)*1000:+.0f}/{tilt():.0f}°")
    print(f"[t{t}] 顶起 {z_lift*1000:+6.1f} 倾角 {t_lift:4.1f}° | 车退 {abs(ch.pose[0]-x0)*1000:4.0f} mm → "
          f"盒子 Δx {(float(box()[0])-bx0)*1000:+7.1f}  z {(float(box()[2])-z0)*1000:+7.1f}  倾角 {tilt():5.1f}° | {' '.join(marks)}", flush=True)
    rows.append((z_lift*1000, (float(box()[0])-bx0)*1000, (float(box()[2])-z0)*1000, tilt()))
print("\n===== 汇总（顶起mm / Δx / z / 倾角°） =====", flush=True)
for r in rows: print("  " + "  ".join(f"{v:+7.1f}" for v in r), flush=True)
ok = sum(1 for z, dx, zz, ti in rows if z > 10 and dx > 60 and ti < 15)
print(f"[sum] 顶起且被带走且倾角<15° {ok}/{len(rows)}", flush=True)
env.close(); simulation_app.close()
