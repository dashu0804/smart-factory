#!/usr/bin/env python3
"""搬箱：顶起 → 稳住 → 低速搬运（分阶段诊断版）。

阶段：A 到位+上顶；B 静置 30 帧测相对位姿漂移；C 双臂后退 0.30 m（走 IK 动作通道，物理推进）；
      D 底盘低速后退 0.15 m；E 下降到转运平台高度附近。
每阶段打印 盒子 z、盒子−夹爪中点 的相对位移，用来判断"夹住了"还是"只是托着"。
"""
import argparse, math, sys
import gymnasium as gym, numpy as np, torch
from isaaclab.app import AppLauncher
sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")
p = argparse.ArgumentParser()
p.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
p.add_argument("--trials", type=int, default=2)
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
def mid(side):
    A = arms[side]; i1 = A.data.body_names.index("gripper"); i2 = A.data.body_names.index("jaw")
    return 0.5 * (A.data.body_pos_w[0, i1].cpu().numpy() + A.data.body_pos_w[0, i2].cpu().numpy())
def box(): return crate.data.root_pos_w[0].cpu().numpy().astype(float)
def rel(): return box() - 0.5 * (mid("left") + mid("right"))
def act(x=0.0, z=0.0):
    v = torch.zeros(1, 16, device=env.device, dtype=torch.float32)
    v[0, 0] = x; v[0, 2] = z; v[0, 8] = x; v[0, 10] = z
    return v
QL = np.array([6.0, 60.0, -20.0, -65.0, 90.0, -5.0])
QR = np.array([6.0, 60.0, -20.0, -65.0, -90.0, -5.0])
rows = []
rng = np.random.default_rng(3)
for t in range(a.trials):
    ok_lift = False
    for attempt in range(6):                      # 顶起概率约五成，最多试 6 次
        env.reset(); ch.set_pose(2.64, 0.85, math.pi); adv(40)
        b0 = box(); z0 = float(b0[2]); r0 = rel()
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
        z_up = float(box()[2]); r_up = rel()
        print(f"[t{t}] 尝试{attempt+1} 上顶 {(z_up-z0)*1000:+7.1f} mm  (左中点 {np.round(mid('left'),3)} 右 {np.round(mid('right'),3)})", flush=True)
        if z_up - z0 > 0.010:
            ok_lift = True; break
    if not ok_lift:
        print(f"[t{t}] 判定：6 次都没顶起来，放弃", flush=True); rows.append((0,0,0,0)); continue
    adv(30); z_hold = float(box()[2])
    print(f"[t{t}] B 静置 {(z_hold-z0)*1000:+7.1f} mm", flush=True)
    # C：双臂向后（本体 -X）平移 0.30 m，走 IK 动作通道
    for _ in range(40):
        env.step(act(x=-0.0075)); env.scene.update(dt=env.step_dt)
    z_c = float(box()[2]); r_c = rel()
    print(f"[t{t}] C 手臂后撤 0.30 m：盒子 z {(z_c-z0)*1000:+7.1f} mm  相对 Δ{np.round((r_c-r_up)*1000,1)}", flush=True)
    # D：底盘低速后退 0.15 m
    n = int(0.15 / (0.02 * env.step_dt))
    for _ in range(max(n, 10)):
        ch.step(0.02, 0.0, 0.0, env.step_dt)
        env.step(act()); env.scene.update(dt=env.step_dt)
    z_d = float(box()[2]); r_d = rel()
    print(f"[t{t}] D 底盘后退 0.15 m：盒子 z {(z_d-z0)*1000:+7.1f} mm  相对 Δ{np.round((r_d-r_c)*1000,1)}", flush=True)
    print(f"[t{t}] 盒子 x {b0[0]:.3f}→{box()[0]:.3f} y {b0[1]:.3f}→{box()[1]:.3f}", flush=True)
    rows.append(((z_hold-z0)*1000, (z_c-z0)*1000, (z_d-z0)*1000, (box()[0]-b0[0])*1000))
print("\n===== 汇总（抬升 mm / 手臂撤离 / 底盘撤离 / 盒子位移 mm） =====", flush=True)
for r in rows: print("  " + "  ".join(f"{v:+7.1f}" for v in r), flush=True)
env.close(); simulation_app.close()
