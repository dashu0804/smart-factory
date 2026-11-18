#!/usr/bin/env python3
"""标定夹爪真实接触点相对 body 原点的偏移（竖直 + 水平两个探针）。

关键修正：
  1. 直接推进物理（不走 action manager），否则 set_joint_position_target 被覆盖；
  2. 探针前先静置 40 帧，确认盒子稳定（相邻 10 帧 z 变化 < 0.05 mm）；
  3. 接触判定：盒子 z（或 x）连续 2 帧偏离 > 0.5 mm，避免把 tick 沉降当接触。

用法：~/isaac-sim-6.0.1/python.sh tools/calib_offset.py --headless
"""
import argparse, math, sys
import gymnasium as gym, numpy as np, torch
from isaaclab.app import AppLauncher
sys.path.insert(0, "/home/y7000/leisaac/source/leisaac")
p = argparse.ArgumentParser()
p.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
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
arm = env.scene["left_arm"]
ZL = np.array([-110, -100, -100, -95, -160, -10.0]); ZH = np.array([110, 100, 90, 95, 160, 100.0])

def bpos(n):
    i = arm.data.body_names.index(n); return arm.data.body_pos_w[0, i].cpu().numpy().astype(float)
def mid(): return 0.5 * (bpos("gripper") + bpos("jaw"))
def adv(n=1):
    for _ in range(n):
        env.scene.write_data_to_sim(); env.sim.step(render=False); env.scene.update(dt=env.step_dt)
def send(q6, n=2):
    t = torch.tensor(np.radians(np.clip(q6, ZL, ZH)), dtype=torch.float32, device=env.device).unsqueeze(0)
    arm.set_joint_position_target(t); adv(n)
def cpos(): return crate.data.root_pos_w[0].cpu().numpy().astype(float)

env.reset(); ch.set_pose(2.64, 0.85, math.pi)
# 跳到起始姿态后再静置
q_home = np.array([6.0, 45.0, -40.0, 75.0, 0.0, -5.0])
for i in range(1, 41):
    send(q_home * (i / 40.0), 2)
adv(40)
z_prev = float(cpos()[2])
adv(10)
z_now = float(cpos()[2])
print(f"[settle] 静置后盒 z {z_now:.5f}（10 帧漂移 {(z_now-z_prev)*1000:+.3f} mm）", flush=True)
c = cpos(); RIM_TOP = c[2] + 0.0904
FRONT_X = c[0] + 0.112          # 盒体 +X 侧外表面（含翻边外伸）
print(f"[base] 盒心 {np.round(c,4)} 箱沿顶面 z={RIM_TOP:.4f} 前壁 x≈{FRONT_X:.4f}", flush=True)

def contact_watch(fn, key, ref, n_max, step_deg=0.3, label=""):
    base = ref()
    hist = []
    for k in range(1, n_max + 1):
        fn(k)
        v = ref()
        d = v - base
        hist.append(d)
        if k >= 3 and abs(hist[-1]) > 5e-4 and abs(hist[-2]) > 5e-4 and (hist[-1] * hist[-2] > 0):
            print(f"  ★ {label} k={k} 位移 {d*1000:+.2f} mm  body 中点 {np.round(mid(),4)}", flush=True)
            return True, mid().copy(), d
        if k % 10 == 0:
            print(f"  {label} k={k:2d} 位移 {d*1000:+.2f} mm 中点 {np.round(mid(),4)}", flush=True)
    return False, None, None

# ---- 探针 1：竖直（往下压箱沿） ----
print("\n[探针 1] 竖直：从箱沿上方逐 0.3° 下压 lift", flush=True)
q0 = q_home.copy()
def fn1(k):
    q = q0.copy(); q[1] = q0[1] - 0.3 * k
    send(q, 3)
ok1, m1, d1 = contact_watch(fn1, "z", lambda: float(cpos()[2]), 120, label="v")
if ok1:
    DZ = m1[2] - RIM_TOP
    print(f"[结果 1] 接触时 body 中点 z={m1[2]:.4f}，箱沿 {RIM_TOP:.4f} → 指端比 body 中点**低 {DZ*1000:+.1f} mm**", flush=True)
    print(f"[结果 1] 即 tip_z ≈ body_mid_z - ({DZ*1000:+.1f}) mm", flush=True)
else:
    DZ = None
    print("[结果 1] 未检出接触", flush=True)

# ---- 探针 2：水平（往 -X 压前壁） ----
print("\n[探针 2] 水平：从盒子前方朝 -X 推，每次 +0.3° 伸直肘", flush=True)
env.reset(); ch.set_pose(2.64, 0.85, math.pi)
q2 = np.array([6.0, 50.0, -55.0, 70.0, 0.0, -5.0])
for i in range(1, 41):
    send(q2 * (i / 40.0), 2)
adv(40)
print(f"  起点 中点 {np.round(mid(),4)} 盒x {cpos()[0]:.4f}", flush=True)
def fn2(k):
    q = q2.copy(); q[2] = q2[2] + 0.3 * k
    send(q, 3)
ok2, m2, d2 = contact_watch(fn2, "x", lambda: float(cpos()[0]), 120, label="h")
if ok2:
    DX = m2[0] - FRONT_X
    print(f"[结果 2] 接触时 body 中点 x={m2[0]:.4f}，前壁 {FRONT_X:.4f} → 指端比 body 中点**靠后/前 {DX*1000:+.1f} mm**", flush=True)
else:
    print("[结果 2] 未检出接触", flush=True)

env.close(); simulation_app.close()
