#!/usr/bin/env python3
"""从下方顶横杆：**鲁棒性优先**搜索。每个候选姿态用 2 组 ±2° jitter 各做一次完整动作，
取"最差那次"的抬升量作为评分——只保留"邻居也能成"的姿态，避免上一篇那种刀锋式偶然成功。
"""
import argparse, itertools, math, sys
import gymnasium as gym, numpy as np, torch
from isaaclab.app import AppLauncher
sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")
p = argparse.ArgumentParser()
p.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
p.add_argument("--cands", type=int, default=16)
p.add_argument("--reps", type=int, default=2)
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
def mid_of(side):
    A = arms[side]; i1 = A.data.body_names.index("gripper"); i2 = A.data.body_names.index("jaw")
    return 0.5 * (A.data.body_pos_w[0, i1].cpu().numpy() + A.data.body_pos_w[0, i2].cpu().numpy())
def kin(side, q6):
    A = arms[side]
    t = torch.tensor(np.radians(np.clip(q6, ZL, ZH)), dtype=torch.float32, device=env.device).unsqueeze(0)
    A.write_joint_state_to_sim(t, torch.zeros_like(t)); adv(1)
    return mid_of(side)

env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(50)
c = crate.data.root_pos_w[0].cpu().numpy().astype(float)
BAR = {"left": np.array([c[0], c[1] - 0.179, c[2] + 0.020]),
       "right": np.array([c[0], c[1] + 0.179, c[2] + 0.020])}
TGT = {s: BAR[s] + np.array([-0.010, (-0.008 if s == "left" else 0.008), -0.055]) for s in BAR}
print(f"[base] 盒心 {np.round(c,4)}", flush=True)

# 用已验证的族（wflex -65、wroll ±90、lift 55~65、elbow -30~-20）做小范围候选
CANDS = []
for lift in (55, 60, 65):
    for elbow in (-30, -25, -20):
        for pan_l, pan_r in ((6, 6), (12, 6), (6, 12), (12, 12)):
            ql = np.array([pan_l, lift, elbow, -65.0, 90.0, -5.0])
            qr = np.array([pan_r, lift, elbow, -65.0, -90.0, -5.0])
            dl = float(np.linalg.norm(kin("left", ql) - TGT["left"]))
            dr = float(np.linalg.norm(kin("right", qr) - TGT["right"]))
            CANDS.append((dl + dr, ql, qr))
CANDS.sort(key=lambda x: x[0])
CANDS = CANDS[: a.cands]
print(f"[cand] 候选 {len(CANDS)} 组（按 body 中点距目标排序）", flush=True)

rng = np.random.default_rng(11)
scores = []
for ci, (d, ql0, qr0) in enumerate(CANDS):
    lifts = []
    for rep in range(a.reps):
        env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(30)
        z0 = float(crate.data.root_pos_w[0, 2])
        ql = ql0.copy(); qr = qr0.copy()
        if rep > 0:
            ql[:5] += rng.normal(0, 2.0, 5); qr[:5] += rng.normal(0, 2.0, 5)
        for i in range(1, 41):
            f = i / 40.0
            set_targets({"left": ql * f, "right": qr * f}); adv(2)
        for k in range(1, 26):
            set_targets({"left": np.concatenate([[ql[0]], [ql[1] + k], [ql[2] - 0.5 * k], ql[3:]]),
                         "right": np.concatenate([[qr[0]], [qr[1] + k], [qr[2] - 0.5 * k], qr[3:]])})
            adv(3)
        adv(20)
        lifts.append((float(crate.data.root_pos_w[0, 2]) - z0) * 1000)
    worst, best = min(lifts), max(lifts)
    scores.append((worst, best, ci, ql0, qr0))
    print(f"[c{ci}] 距离 {d*1000:5.1f} mm  两次抬升 {['%+.1f' % v for v in lifts]}  最差 {worst:+.1f}", flush=True)

scores.sort(reverse=True, key=lambda s: (s[0], s[1]))
print("\n===== 鲁棒性排名（按最差一次） =====", flush=True)
for worst, best, ci, ql0, qr0 in scores[:6]:
    print(f"最差 {worst:+7.1f}  最好 {best:+7.1f}  c{ci}  L{np.round(ql0[:5],0)} R{np.round(qr0[:5],0)}", flush=True)
print(f"[sum] {sum(1 for s in scores if s[0] > 10)}/{len(scores)} 组两次都 >10 mm", flush=True)
env.close(); simulation_app.close()
