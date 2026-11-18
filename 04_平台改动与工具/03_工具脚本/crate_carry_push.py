#!/usr/bin/env python3
"""搬箱：顶起后**持续出力**（目标点始终高于箱子）+ 底盘低速平移，看箱子是否被"托着带走"。

思路：位置控制下若目标等于当前位置，伺服就不再出力（N≈mg）。本脚本在顶起后把
shoulder_lift 目标再抬高 3°，使控制器在整个搬运过程中**持续施加向上力矩**，
再以 0.01 m/s 平移底盘，逐段记录"箱子相对底盘"的漂移。
"""
import argparse, math, sys
import gymnasium as gym, numpy as np, torch
from isaaclab.app import AppLauncher
sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")
p = argparse.ArgumentParser()
p.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
p.add_argument("--trials", type=int, default=3)
p.add_argument("--extra", type=float, default=3.0, help="顶起后额外抬 shoulder_lift 角度")
p.add_argument("--speed", type=float, default=0.01)
p.add_argument("--dist", type=float, default=0.15)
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
    q = crate.data.root_quat_w[0].cpu().numpy().astype(float)   # XYZW
    x, y, z, w = q
    # 箱子自身 Z 轴与世界 Z 的夹角
    up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
QL = np.array([6.0, 60.0, -20.0, -65.0, 90.0, -5.0]); QR = np.array([6.0, 60.0, -20.0, -65.0, -90.0, -5.0])
rng = np.random.default_rng(5)
rows = []
for t in range(a.trials):
    lifted = False
    for attempt in range(6):
        env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(40)
        b0 = box(); z0 = float(b0[2]); x0 = ch.pose[0]; bx0 = float(b0[0])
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
        print(f"[t{t}] 6 次都没顶起来", flush=True); rows.append((0, 0, 0)); continue
    z_lift = float(box()[2]) - z0
    # 持续出力：目标再抬高 extra°，保持整个搬运过程施加向上力矩
    QL2 = ql.copy(); QR2 = qr.copy()
    QL2[1] += 25 + a.extra; QL2[2] -= 12.5; QR2[1] += 25 + a.extra; QR2[2] -= 12.5
    set_targets({"left": QL2, "right": QR2}); adv(10)
    z_hold = float(box()[2]) - z0; bx_hold = float(box()[0]) - bx0
    print(f"[t{t}]   顶起后坐标：盒子 z {(float(box()[2])-z0)*1000:+.1f} mm  倾角 {tilt():5.1f}°", flush=True)
    n = int(a.dist / (a.speed * env.step_dt))
    marks = []
    for i in range(max(n, 10)):
        ch.step(a.speed, 0.0, 0.0, env.step_dt)
        set_targets({"left": QL2, "right": QR2}); adv(1)
        if (i + 1) % max(n // 3, 1) == 0:
            marks.append(f"{abs(ch.pose[0]-x0)*1000:.0f}mm→{(float(box()[0])-bx0)*1000:+.0f}/{(float(box()[2])-z0)*1000:+.0f}")
    dx_box = float(box()[0]) - bx0; z_end = float(box()[2]) - z0; dx_ch = abs(ch.pose[0] - x0)
    print(f"[t{t}] 顶起 {z_lift*1000:+6.1f}  持续出力后 {z_hold*1000:+6.1f} mm | 车退 {dx_ch*1000:4.0f} mm "
          f"→ 盒子 Δx {dx_box*1000:+7.1f}  z {z_end*1000:+7.1f} mm  倾角 {tilt():5.1f}° | 进度 {' '.join(marks)}", flush=True)
    rows.append((z_lift*1000, dx_box*1000, z_end*1000))
print("\n===== 汇总 =====", flush=True)
for r in rows: print("  " + "  ".join(f"{v:+7.1f}" for v in r), flush=True)
carried = sum(1 for _, dx, dz in rows if dx > 60 and dz > 10)
print(f"[sum] 顶起 {sum(1 for z,_,_ in rows if z>10)}/{len(rows)}；顶起且被带走(Δx>60mm, 高度保持>10mm) {carried}/{len(rows)}", flush=True)
env.close(); simulation_app.close()
