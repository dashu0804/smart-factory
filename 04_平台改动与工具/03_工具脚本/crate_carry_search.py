#!/usr/bin/env python3
"""搬箱：以"能不能拖着走且不翻"为目标的姿态搜索。

每个候选：到位 → 上顶 25° → 保持 1° 额外出力 → 底盘以 0.01 m/s 后退 0.15 m。
打分：成功 = 箱子跟随（Δx > 100 mm）且 高度在 +5~45 mm 且 倾角 < 15°。
候选围绕已验证的族（lift 55~65、elbow −30~−20、wflex −75~−55、wroll ±90、pan 3~12）随机采样。
"""
import argparse, math, sys, itertools
import gymnasium as gym, numpy as np, torch
from isaaclab.app import AppLauncher
sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")
p = argparse.ArgumentParser()
p.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
p.add_argument("--cands", type=int, default=12)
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
    x, y, z, w = crate.data.root_quat_w[0].cpu().numpy().astype(float)
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))

def one(ql, qr, extra):
    """跑一次完整动作，返回 (lift_mm, dx_mm, dz_mm, tilt_deg)。"""
    env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(40)
    z0 = float(box()[2]); x0 = ch.pose[0]; bx0 = float(box()[0])
    for i in range(1, 41):
        f = i / 40.0
        set_targets({"left": ql * f, "right": qr * f}); adv(2)
    for k in range(1, 26):
        set_targets({"left": np.concatenate([[ql[0]], [ql[1] + k], [ql[2] - 0.5 * k], ql[3:]]),
                     "right": np.concatenate([[qr[0]], [qr[1] + k], [qr[2] - 0.5 * k], qr[3:]])})
        adv(3)
    lift = (float(box()[2]) - z0) * 1000
    if lift < 10:
        return lift, 0.0, 0.0, tilt()
    QL2 = ql.copy(); QR2 = qr.copy()
    QL2[1] += 25 + extra; QL2[2] -= 12.5; QR2[1] += 25 + extra; QR2[2] -= 12.5
    n = int(a.dist / (a.speed * env.step_dt))
    for _ in range(max(n, 10)):
        ch.step(a.speed, 0.0, 0.0, env.step_dt)
        set_targets({"left": QL2, "right": QR2}); adv(1)
    return lift, (float(box()[0]) - bx0) * 1000, (float(box()[2]) - z0) * 1000, tilt()

grid = []
for lift, elbow, wflex, wroll in itertools.product((56, 60, 64), (-28, -22), (-72, -62), (90, 96)):
    for pan in (4, 8, 12):
        ql = np.array([pan, lift, elbow, wflex, wroll, -5.0])
        qr = np.array([pan, lift, elbow, wflex, -wroll, -5.0])
        grid.append((ql, qr))
rng = np.random.default_rng(21); rng.shuffle(grid)
grid = grid[: a.cands]
print(f"[cand] 候选 {len(grid)} 组，每组一次完整拖动", flush=True)
best = []
for i, (ql, qr) in enumerate(grid):
    lift, dx, dz, ti = one(ql, qr, extra=1.0)
    ok = lift > 10 and dx > 100 and 5 < dz < 45 and ti < 15
    print(f"[c{i:02d}] lift {lift:+6.1f}  Δx {dx:+7.1f}  Δz {dz:+7.1f}  倾角 {ti:5.1f}°  "
          f"{'✅' if ok else ''}  L{[int(v) for v in ql[:5]]}", flush=True)
    best.append((ok, ti, abs(dz), dx, ql, qr, lift))
best.sort(key=lambda r: (not r[0], r[1], r[2]))
print("\n===== 排名（先看成功、再看倾角） =====", flush=True)
for ok, ti, adz, dx, ql, qr, lift in best[:5]:
    print(f"  {'✅' if ok else '  '} 倾角 {ti:5.1f}°  |Δz| {adz:6.1f}  Δx {dx:+7.1f}  lift {lift:+6.1f}  "
          f"L{[int(v) for v in ql[:5]]} R{[int(v) for v in qr[:5]]}", flush=True)
print(f"[sum] 成功 {sum(1 for r in best if r[0])}/{len(best)}", flush=True)
env.close(); simulation_app.close()
