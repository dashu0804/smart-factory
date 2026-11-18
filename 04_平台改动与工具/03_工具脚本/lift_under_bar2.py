#!/usr/bin/env python3
"""从下方顶提手横杆 v2（带坐标依据）：
标定结果：腕部朝下时 body 中点 ≈ 箱沿高度时，**指端已伸进箱内**（竖直偏移仅 ±3 mm）。
所以"顶横杆"要用腕朝**上**的族：body 中点放到横杆正下方 (bar_x, bar_y-0.010, bar_z-0.055)，
再每 1° 抬 shoulder_lift，看盒子是否被顶起。
"""
import argparse, itertools, math, sys
import gymnasium as gym, numpy as np, torch
from isaaclab.app import AppLauncher
sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")
p = argparse.ArgumentParser()
p.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
p.add_argument("--top", type=int, default=6)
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

def bpos(side, n):
    A = arms[side]; i = A.data.body_names.index(n)
    return A.data.body_pos_w[0, i].cpu().numpy().astype(float)
def mid_of(side): return 0.5 * (bpos(side, "gripper") + bpos(side, "jaw"))
def adv(n=1):
    for _ in range(n):
        env.scene.write_data_to_sim(); env.sim.step(render=False); env.scene.update(dt=env.step_dt)
def set_targets(qmap):
    for s, q in qmap.items():
        t = torch.tensor(np.radians(np.clip(q, ZL, ZH)), dtype=torch.float32, device=env.device).unsqueeze(0)
        arms[s].set_joint_position_target(t)
def kin(side, q6):
    A = arms[side]
    t = torch.tensor(np.radians(np.clip(q6, ZL, ZH)), dtype=torch.float32, device=env.device).unsqueeze(0)
    A.write_joint_state_to_sim(t, torch.zeros_like(t)); adv(1)
    return mid_of(side)

env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(20)
adv(30)
c = crate.data.root_pos_w[0].cpu().numpy().astype(float)
BAR = {"left": np.array([c[0], c[1] - 0.179, c[2] + 0.020]),
       "right": np.array([c[0], c[1] + 0.179, c[2] + 0.020])}
print(f"[base] 盒心 {np.round(c,4)} 横杆 左 {np.round(BAR['left'],4)} 右 {np.round(BAR['right'],4)}", flush=True)

# 目标：body 中点正好在横杆下方 55 mm、贴外侧 8 mm
TGT = {s: BAR[s] + np.array([-0.010, (-0.008 if s == "left" else 0.008), -0.055]) for s in BAR}
print(f"[target] body 中点目标 左 {np.round(TGT['left'],4)} 右 {np.round(TGT['right'],4)}", flush=True)

BEST = {}
for side in ("left", "right"):
    pans = (-6, 0, 6, 12, 18, 24) if side == "left" else (-24, -18, -12, -6, 0, 6)
    rows = []
    for pan, lift, elbow, wflex, wroll in itertools.product(pans, (30, 40, 50, 60), (-70, -55, -40, -25), (-95, -80, -65), (-90, 0, 90)):
        m = kin(side, [pan, lift, elbow, wflex, wroll, -5.0])
        rows.append((float(np.linalg.norm(m - TGT[side])), pan, lift, elbow, wflex, wroll, m))
    rows.sort(key=lambda r: r[0])
    BEST[side] = rows[:6]
    print(f"\n[{side}] 最贴近目标 6 组：", flush=True)
    for d, pan, lift, elbow, wflex, wroll, m in rows[:6]:
        print(f"   距 {d*1000:5.1f} mm  pan{pan:>4} lift{lift:>3} elbow{elbow:>4} wflex{wflex:>4} wroll{wroll:>4}  中点 {np.round(m,3)}", flush=True)

print("\n" + "=" * 74, flush=True)
res = []
for k in range(min(a.top, len(BEST["left"]), len(BEST["right"]))):
    dl, pan, lift, elbow, wflex, wroll, _ = BEST["left"][k]
    dr, pan2, lift2, elbow2, wflex2, wroll2, _ = BEST["right"][k]
    ql = np.array([pan, lift, elbow, wflex, wroll, -5.0], float)
    qr = np.array([pan2, lift2, elbow2, wflex2, wroll2, -5.0], float)
    env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(30)
    z0 = float(crate.data.root_pos_w[0, 2])
    for i in range(1, 41):
        f = i / 40.0
        step_q = {"left": ql * f, "right": qr * f}
        set_targets(step_q); adv(2)
    z_pre = float(crate.data.root_pos_w[0, 2])
    zmax = z_pre
    hit = None
    for kk in range(1, 26):                      # 每 1° 上顶，最多 25°
        set_targets({"left": np.concatenate([[ql[0]], [ql[1] + kk], [ql[2] - 0.5 * kk], ql[3:]]),
                     "right": np.concatenate([[qr[0]], [qr[1] + kk], [qr[2] - 0.5 * kk], qr[3:]])})
        adv(3)
        z = float(crate.data.root_pos_w[0, 2])
        if hit is None and z - z0 > 0.002:
            hit = kk
            print(f"[c{k}] 第 {kk}° 顶到箱子 z {(z-z0)*1000:+.1f} mm", flush=True)
        zmax = max(zmax, z)
    print(f"[c{k}] 到位 {(z_pre-z0)*1000:+6.1f}  最高 {(zmax-z0)*1000:+7.1f}  最终 {(float(crate.data.root_pos_w[0,2])-z0)*1000:+7.1f} mm", flush=True)
    res.append(((zmax - z0) * 1000, k, hit))
res.sort(reverse=True)
print("\n===== 前 5 名 =====", flush=True)
for v, k, hit in res[:5]:
    print(f"最高 {v:+7.1f} mm  (c{k}, 首次接触 {hit})", flush=True)
print(f"[sum] {sum(1 for r in res if r[0] > 20)}/{len(res)} 组 >20 mm", flush=True)
env.close(); simulation_app.close()
