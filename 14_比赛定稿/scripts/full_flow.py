#!/usr/bin/env python3
"""全流程串联：出生点 → 香蕉作业位 → 夹香蕉入盒 → 茄子作业位 → 夹茄子入盒 → 停放区。

与 `scripts/evaluation/eval_act_smartfactory.py` 的区别：
  * 一个仿真进程里跑**两段不同模型**（香蕉 3.7 端口 5556 / 茄子 v5 端口 5557）；
  * 每段作业之间用底盘闭环换位（香蕉位 y=0.95、茄子位 y=0.80，都是 x=2.70、yaw=180°）；
  * 全过程录帧，最后把每一段导航的目标/实测/残差写进 `nav_path.json`（航点参数可复用）。

用法（Isaac Sim 的 python）：
    ~/isaac-sim-6.0.1/python.sh tools/full_flow.py --headless \
        --out runs/full_flow --record_dir runs/full_flow/rec --save_frames

两个策略服务端要先起好（见 tools/run_full_flow.sh）。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import socket
import sys
import time

# ── 让 `leisaac` 包可 import（不依赖 editable 安装）────────────────────────────
_p = os.path.dirname(os.path.abspath(__file__))
while _p != os.path.dirname(_p):
    if os.path.isdir(os.path.join(_p, "source", "leisaac")):
        sys.path.insert(0, os.path.join(_p, "source", "leisaac"))
        break
    _p = os.path.dirname(_p)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="Full-flow: banana -> eggplant -> parking.")
parser.add_argument("--task", type=str, default="LeIsaac-SmartFactory-v0")
parser.add_argument("--host", type=str, default="127.0.0.1")
# 两段模型
parser.add_argument("--banana_port", type=int, default=5556)
parser.add_argument("--banana_horizon", type=int, default=10)
parser.add_argument("--banana_max_steps", type=int, default=700)
parser.add_argument("--egg_port", type=int, default=5557)
parser.add_argument("--egg_horizon", type=int, default=10)   # 第六版定稿值；第五版才是 5
parser.add_argument("--egg_max_steps", type=int, default=1600)
# 位姿
parser.add_argument("--spawn", type=str, default="0.45,2.55,0.0")
parser.add_argument("--banana_pose", type=str, default="2.70,0.95,3.1415926")
parser.add_argument("--egg_pose", type=str, default="2.70,0.80,3.1415926")
parser.add_argument("--park_goal", type=str, default="3.55,2.55,1.5708")
# 收臂
parser.add_argument("--park_steps", type=int, default=45)
parser.add_argument("--banana_park_pose", type=str, default="6.5,10.0,-75.6,91.4,-1.5,93.6",
                    help="右臂复位目标（度），19 条香蕉示范末帧均值")
parser.add_argument("--egg_park_pose", type=str, default="0,0,0,0,0,0",
                    help="左臂复位目标（度），默认回初始位（安全、不碰货架）")
# 杂项
parser.add_argument("--out", type=str, default="/home/y7000/leisaac/runs/full_flow")
parser.add_argument("--record_dir", type=str, default="")
parser.add_argument("--save_frames", action="store_true")
parser.add_argument("--dump_every", type=int, default=90)
parser.add_argument("--drive_max_steps", type=int, default=1600)
parser.add_argument("--pose_jitter_mm", type=float, default=0.0,
                    help="跳过导航时给作业位加的随机位姿误差（模拟导航残差，±mm）")
parser.add_argument("--pose_jitter_deg", type=float, default=0.0,
                    help="同上，偏航角 ±度")
parser.add_argument("--campaign_start", type=int, default=1,
                    help="回合编号起点（分段续跑用）")
parser.add_argument("--park_mode", type=str, default="pre",
                    choices=["pre", "fixed"],
                    help="抓取后手臂复位目标：pre=抓取前姿态，fixed=固定演示末帧姿态")
parser.add_argument("--campaign", type=int, default=1,
                    help="重复整个计划的回合数（统计成功率用）")
parser.add_argument("--no_nav", action="store_true",
                    help="跳过导航段，直接摆到各作业位（测抓取成功率，省时间）")
parser.add_argument("--order", type=str, default="banana_first",
                    choices=("banana_first", "egg_first"),
                    help="抓取顺序：先香蕉后茄子 / 先茄子后香蕉（茄子对画面更敏感，空盒时更稳）")
parser.add_argument("--only", type=str, default="all", choices=("all", "nav", "banana", "egg"),
                    help="冒烟测试：只跑某一段")
parser.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = bool(args_cli.headless_flag)

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

# ── 以下 import 必须在 AppLauncher 之后 ───────────────────────────────────────
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from PIL import Image  # noqa: E402

import leisaac  # noqa: F401,E402
from leisaac.utils.chassis import ChassisController  # noqa: E402
from leisaac.assets.robots.lerobot import (  # noqa: E402
    SO101_FOLLOWER_MOTOR_LIMITS,
    SO101_FOLLOWER_USD_JOINT_LIMLITS,
)
from leisaac.utils.sim_modes import ensure_observations  # noqa: E402

JOINT_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = ("front", "left_wrist", "right_wrist")
PI = math.pi


# ══════════════════════════════ 策略客户端 ══════════════════════════════════
class ActClient:
    def __init__(self, host: str, port: int, timeout: float = 120.0):
        self.sock = socket.socket()
        self.sock.settimeout(timeout)
        self.sock.connect((host, port))
        self._f = self.sock.makefile("rb")

    def infer(self, images: dict, state: np.ndarray) -> np.ndarray:
        payload = {}
        for k, img in images.items():
            buf = io.BytesIO()
            Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="PNG")
            payload[k] = base64.b64encode(buf.getvalue()).decode()
        req = json.dumps({"images": payload,
                          "state": np.asarray(state).reshape(-1).tolist()}) + "\n"
        self.sock.sendall(req.encode())
        line = self._f.readline()
        if not line:
            raise RuntimeError("策略服务端断开了连接")
        resp = json.loads(line.decode().strip())
        if resp.get("error"):
            raise RuntimeError(f"策略服务端报错: {resp['error']}")
        return np.asarray(resp["actions"], dtype=np.float32)

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def obs_to_request(obs: dict):
    """env 的 policy 观测组 → (三路 uint8 图, 12 维 state)。

    state 换算必须与 `scripts/convert/hdf5_to_lerobot_v3.py` 完全一致。
    """
    images = {}
    for k in CAMERAS:
        img = obs[k]
        if isinstance(img, torch.Tensor):
            img = img[0].cpu().numpy()
        images[k] = np.asarray(img, dtype=np.uint8)

    def _conv(key: str) -> np.ndarray:
        v = obs[key]
        if isinstance(v, torch.Tensor):
            v = v[0].cpu().numpy()
        v = np.asarray(v, dtype=np.float64).reshape(1, -1)[:, :6]
        out = np.zeros_like(v)
        for j, name in enumerate(JOINT_ORDER):
            j_lo, j_hi = SO101_FOLLOWER_USD_JOINT_LIMLITS[name]
            m_lo, m_hi = SO101_FOLLOWER_MOTOR_LIMITS[name]
            deg = v[:, j] - np.radians(j_lo)
            out[:, j] = deg / np.radians(j_hi - j_lo) * (m_hi - m_lo) + m_lo
        return out.reshape(-1)

    state = np.concatenate([_conv("left_joint_pos"), _conv("right_joint_pos")])
    return images, state


def object_pose(env, name: str) -> np.ndarray:
    return env.scene[name].data.root_pos_w[0].cpu().numpy().astype(np.float64)


KEEP_OBJECTS = ("banana", "eggplant", "crate")


def snapshot_objects(env):
    """记住货物的位姿+速度。

    ``env.reset()`` 会把香蕉/茄子/盒子全部送回出生位（这正是"香蕉从盒子里
    复位到盒子外"的原因），所以每次为了刷新相机而 reset 之前先拍快照，
    reset 之后立刻写回去。
    """
    snap = {}
    for name in KEEP_OBJECTS:
        try:
            snap[name] = env.scene[name].data.root_state_w.clone()
        except Exception as exc:  # pragma: no cover - 缺物体时跳过
            print(f"[nav] 快照 {name} 失败: {exc}", flush=True)
    return snap


def restore_objects(env, snap) -> None:
    ids = torch.tensor([0], device=env.device, dtype=torch.int32)
    for name, state in snap.items():
        try:
            env.scene[name].write_root_state_to_sim(state, env_ids=ids)
        except Exception as exc:  # pragma: no cover
            print(f"[nav] 恢复 {name} 失败: {exc}", flush=True)


def object_speed(env, name: str) -> float:
    try:
        v = env.scene[name].data.root_lin_vel_w[0, :3].cpu().numpy()
        return float(np.linalg.norm(v))
    except Exception:
        return 0.0


# ══════════════════════════════ 录像 ════════════════════════════════════════
class Recorder:
    def __init__(self, root: str):
        self.root = root
        self.idx = 0
        self.enabled = bool(root)
        if self.enabled:
            os.makedirs(root, exist_ok=True)

    def save_obs(self, obs: dict, every: int = 1):
        if not self.enabled:
            return
        images, _ = obs_to_request(obs["policy"])
        for cam, im in images.items():
            Image.fromarray(im).save(os.path.join(self.root, f"{cam}_{self.idx:05d}.png"))
        self.idx += 1


# ══════════════════════════════ 底盘闭环 ════════════════════════════════════
def drive_to_pose(env, chassis, goal, max_steps=1600, tol_m=0.004, tol_deg=0.05,
                  recorder: Recorder | None = None, tag: str = ""):
    gx, gy, gyaw = float(goal[0]), float(goal[1]), float(goal[2])
    k = 0
    for k in range(int(max_steps)):
        x, y, yaw = chassis.pose
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        eyaw = math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))
        if dist < tol_m and abs(math.degrees(eyaw)) < tol_deg:
            break
        if dist < 0.03:
            cap, gain = 0.012, 5.0
        elif dist < 0.08:
            cap, gain = 0.030, 4.0
        elif dist < 0.20:
            cap, gain = 0.080, 3.0
        else:
            cap, gain = 0.150, 2.5
        vx_b = max(-cap, min(cap, gain * (dx * math.cos(yaw) + dy * math.sin(yaw))))
        vy_b = max(-cap, min(cap, gain * (-dx * math.sin(yaw) + dy * math.cos(yaw))))
        wz = max(-0.8, min(0.8, 1.5 * eyaw))
        chassis.step(float(vx_b), float(vy_b), float(wz), env.step_dt)
        obs_k, _, _, _, _ = env.step(torch.zeros(1, 16, device=env.device))
        if recorder is not None and recorder.enabled and k % 3 == 0:
            recorder.save_obs(obs_k)
    x, y, yaw = chassis.pose
    d = math.hypot(gx - x, gy - y)
    e = math.degrees(abs(math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))))
    ok = bool(d <= tol_m and e <= tol_deg)
    print(f"[nav] {tag} 目标 ({gx:.3f},{gy:.3f},{math.degrees(gyaw):.1f}°) → "
          f"({x:.4f},{y:.4f},{math.degrees(yaw):.2f}°) 残差 {d*1000:.2f} mm / {e:.3f}° "
          f"{'PASS' if ok else 'FAIL'} ({k} 步)", flush=True)
    return {"tag": tag, "goal": [gx, gy, math.degrees(gyaw)],
            "pose": [float(x), float(y), math.degrees(yaw)],
            "res_mm": d * 1000, "res_deg": e, "ok": ok, "steps": k}


def drive_path(env, chassis, points, max_steps_per_leg=1600, recorder=None, tag=""):
    legs = []
    for i, pt in enumerate(points, start=1):
        legs.append(drive_to_pose(env, chassis, pt, max_steps_per_leg,
                                  recorder=recorder, tag=f"{tag}[{i}/{len(points)}]"))
    return legs


# ══════════════════════════════ 收臂 ════════════════════════════════════════
def park_arm(env, side: str, target_deg, steps: int, recorder: Recorder | None = None):
    arm = env.scene[f"{side}_arm"]
    ids = arm.find_joints(JOINT_ORDER)[0]
    cur = arm.data.joint_pos[0, ids].clone()
    tgt = torch.tensor([math.radians(d) for d in target_deg],
                       device=env.device, dtype=cur.dtype)
    for k in range(steps):
        alpha = (k + 1) / float(steps)
        arm.set_joint_position_target((cur + (tgt - cur) * alpha).unsqueeze(0), joint_ids=ids)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.step_dt)
        if recorder is not None and recorder.enabled:
            try:
                imgs = {cam: env.scene.sensors[cam].data.output["rgb"][0].cpu().numpy().astype(np.uint8)
                        for cam in CAMERAS}
                for cam, im in imgs.items():
                    Image.fromarray(im).save(os.path.join(recorder.root, f"{cam}_{recorder.idx:05d}.png"))
            except Exception:
                pass
        recorder and recorder.enabled and setattr(recorder, "idx", recorder.idx + 1)
    final = np.degrees(arm.data.joint_pos[0, ids].cpu().numpy())
    err = float(np.abs(final - np.asarray(target_deg, dtype=np.float64)).max())
    print(f"[park] {side} 臂复位 关节(deg)={np.round(final, 1).tolist()} 最大误差={err:.1f}°", flush=True)
    return {"final_deg": final.tolist(), "max_err_deg": err}


# ══════════════════════════════ 抓取阶段 ════════════════════════════════════
def grasp_phase(env, obj: str, port: int, horizon: int, max_steps: int,
                rec_base: int, recorder: Recorder | None, out_dir: str,
                dump_every: int = 90):
    """让指定模型接管，直到物体落进盒内（连续 5 步满足判据）。"""
    crate0 = object_pose(env, "crate")
    obj0 = object_pose(env, obj)
    client = ActClient(args_cli.host, port)
    print(f"[{obj}] 连接策略服务端 {args_cli.host}:{port} ✔  初始 {obj} {np.round(obj0, 3)} "
          f"盒 {np.round(crate0, 3)}  horizon={horizon} max_steps={max_steps}", flush=True)

    # 记录"抓取前"的机械臂姿态 —— 抓取结束后复位到这里
    side_name = "left" if obj == "eggplant" else "right"
    _arm = env.scene[f"{side_name}_arm"]
    _ids = _arm.find_joints(JOINT_ORDER)[0]
    pre_deg = np.degrees(_arm.data.joint_pos[0, _ids].cpu().numpy()).astype(np.float64)
    print(f"[{obj}] 抓取前姿态(deg)={np.round(pre_deg, 2).tolist()}（随后复位目标）", flush=True)

    obs, _, _, _, _ = env.step(torch.zeros(1, 16, device=env.device))
    chunk = None
    cnt = 0
    success_step = -1
    best_z = -1e9
    for step in range(max_steps):
        if step % horizon == 0:
            images, state = obs_to_request(obs["policy"])
            chunk = client.infer(images, state)
            if step == 0:
                print(f"[{obj}] 首包动作 shape={chunk.shape} 范围 "
                      f"[{chunk.min():.3f}, {chunk.max():.3f}]", flush=True)
                if args_cli.save_frames:
                    for cam, im in images.items():
                        Image.fromarray(im).save(os.path.join(out_dir, f"{obj}_start_{cam}.png"))
        act = chunk[step % horizon]
        action = torch.from_numpy(np.asarray(act, dtype=np.float32)).unsqueeze(0).to(env.device)
        obs, _, term, trunc, _ = env.step(action)

        if recorder is not None and recorder.enabled:
            recorder.save_obs(obs)

        p = object_pose(env, obj)
        best_z = max(best_z, float(p[2]))
        d = float(np.linalg.norm(p[:2] - crate0[:2]))
        v = object_speed(env, obj)
        if obj == "banana":
            inside = bool(d < 0.11 and (crate0[2] - 0.12) < p[2] < (crate0[2] + 0.04) and v < 0.10)
        else:  # eggplant：交付方给的严格判据
            inside = bool(d < 0.12 and 0.54 < p[2] < 0.70 and v < 0.10)
        cnt = cnt + 1 if inside else 0
        if cnt >= 5:
            success_step = step
            print(f"[{obj}] step {step} 判定成功：{obj} {np.round(p, 3)} 离盒心 {d:.3f} m "
                  f"峰值z {best_z:.3f}", flush=True)
            break
        if step % dump_every == 0:
            side = "right" if obj == "banana" else "left"
            arm = env.scene[f"{side}_arm"]
            jd = np.degrees(arm.data.joint_pos[0].cpu().numpy())
            gi = arm.find_bodies("gripper")[0][0]
            ee = arm.data.body_pos_w[0, gi].cpu().numpy()
            print(f"[{obj}] step {step:4d} {obj} {np.round(p, 3)} 离盒心 {d:.3f} "
                  f"峰值z {best_z:.3f} |v|={v:.3f} | {side}臂(deg) {np.round(jd, 1).tolist()} "
                  f"EE={np.round(ee, 3).tolist()} 指端距物 {float(np.linalg.norm(ee - p)):.3f} m",
                  flush=True)
        if bool(term[0]) or bool(trunc[0]):
            print(f"[{obj}] 终止于 step {step}", flush=True)
            break

    p = object_pose(env, obj)
    d = float(np.linalg.norm(p[:2] - crate0[:2]))
    inside = bool(success_step >= 0)
    print(f"[{obj}] 结果：{np.round(p, 3)} 离盒心 {d:.3f} m 峰值z {best_z:.3f} "
          f"{'✅ 成功' if inside else '❌ 失败'}", flush=True)
    if args_cli.save_frames:
        images, _ = obs_to_request(obs["policy"])
        Image.fromarray(images["front"]).save(os.path.join(out_dir, f"{obj}_end_front.png"))
    client.close()
    return {"object": obj, "ok": inside, "final": p.tolist(), "dxy": d,
            "peak_z": best_z, "success_step": success_step,
            "pre_deg": [float(v) for v in pre_deg]}


# ══════════════════════════════ 主流程 ══════════════════════════════════════
def parse3(s: str):
    v = [float(t) for t in s.split(",")]
    assert len(v) == 3, f"需要 3 个数：{s}"
    return v


def main() -> int:
    os.makedirs(args_cli.out, exist_ok=True)
    recorder = Recorder(args_cli.record_dir)

    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=1)
    env_cfg.use_teleop_device("bi-keyboard")
    ensure_observations(env_cfg)
    env_cfg.seed = 0
    env_cfg.episode_length_s = 1e6
    env_cfg.recorders = None
    for name in ("time_out", "success"):
        if hasattr(env_cfg.terminations, name):
            setattr(env_cfg.terminations, name, None)

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    chassis = ChassisController(env)

    spawn = parse3(args_cli.spawn)
    bpose = parse3(args_cli.banana_pose)
    epose = parse3(args_cli.egg_pose)
    park = parse3(args_cli.park_goal)

    # 香蕉作业位（y=0.95）的折线航点：走廊 → 右转 → 贴到柜前 → 转身正对 → 微调
    # ★ 安全车道 x=2.95：手臂在 home 位前伸约 0.35 m，车身 2.95 时指尖到 2.60，
    #   离开柜面(2.47)还有 13 cm；因此**所有转身与横向平移都在 x=2.95 完成**，
    #   进出作业位只做纯前进/后退 25 cm（避免"转身时手臂扫到柜子/台面"）。
    LANE_X = 2.950
    wp_banana = [
        [2.800, 2.550, 0.0],
        [2.800, 2.550, -PI / 2],
        [2.800, 0.950, -PI / 2],
        [LANE_X, 0.950, -PI],      # 在安全车道转身面向柜子
        bpose,                      # 纯前进 25 cm 贴到作业位
    ]
    # 香蕉位 → 茄子作业位：先后退 25 cm 到安全车道，再侧移 15 cm，再前进
    wp_egg = [
        [LANE_X, 0.950, -PI],
        [LANE_X, 0.800, -PI],
        epose,
    ]
    # 茄子位 → 停放区：先后退到安全车道，再沿走廊开到场地南侧，最后进停放区
    wp_park = [
        [LANE_X, 0.800, -PI],
        [LANE_X, 2.550, -PI],
        [park[0], park[1], park[2]],
    ]
    wp_egg_first = [
        [2.800, 2.550, 0.0],
        [2.800, 2.550, -PI / 2],
        [2.800, 0.800, -PI / 2],
        [LANE_X, 0.800, -PI],
        epose,
    ]
    wp_egg_to_banana_safe = [
        [LANE_X, 0.800, -PI],
        [LANE_X, 0.950, -PI],
        bpose,
    ]
    wp_banana_to_park_safe = [
        [LANE_X, 0.950, -PI],
        [LANE_X, 2.550, -PI],
        [park[0], park[1], park[2]],
    ]

    nav_log = {"spawn": spawn, "banana_pose": bpose, "egg_pose": epose,
               "park_goal": park, "order": args_cli.order, "legs": [], "waypoints": {}}
    def realign(pose, tag):
        """速度闭环开车后相机/传感器世界位姿不刷新 → 必须 reset + set_pose 重新对齐。

        reset 会顺手把货物打回出生位，所以先快照、reset 后再写回。
        """
        snap = snapshot_objects(env)
        env.reset()
        restore_objects(env, snap)
        chassis.set_pose(float(pose[0]), float(pose[1]), float(pose[2]))
        env.step(torch.zeros(1, 16, device=env.device))
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.step_dt)
        kept = {n: np.round(object_pose(env, n)[:2].tolist(), 3) for n in KEEP_OBJECTS}
        print(f"[nav] 已 reset + set_pose({tag}) = ({pose[0]:.4f},{pose[1]:.4f},"
              f"{math.degrees(pose[2]):.2f}°) 并刷新观测；货物 {kept}", flush=True)

    # 先茄子后香蕉的航点（茄子对画面最敏感，空盒时成功率更高）
    wp_to_egg = wp_egg_first
    wp_egg_to_banana = wp_egg_to_banana_safe
    wp_banana_to_park = wp_banana_to_park_safe

    grasp_args = {
        "banana": (args_cli.banana_port, args_cli.banana_horizon,
                   args_cli.banana_max_steps, "right", args_cli.banana_park_pose),
        "eggplant": (args_cli.egg_port, args_cli.egg_horizon,
                     args_cli.egg_max_steps, "left", args_cli.egg_park_pose),
    }
    label = {"banana": "香蕉", "eggplant": "茄子"}

    if args_cli.order == "egg_first":
        ops = [("nav", "茄子作业位", wp_to_egg),
               ("grasp", "eggplant", None),
               ("nav", "香蕉作业位", wp_egg_to_banana),
               ("grasp", "banana", None),
               ("nav", "停放区", wp_banana_to_park)]
    else:
        ops = [("nav", "香蕉作业位", wp_banana),
               ("grasp", "banana", None),
               ("nav", "茄子作业位", wp_egg),
               ("grasp", "eggplant", None),
               ("nav", "停放区", wp_park)]

    if args_cli.only == "banana":
        ops = [("grasp", "banana", None)]
    elif args_cli.only == "egg":
        ops = [("grasp", "eggplant", None)]
    elif args_cli.only == "nav":
        ops = [o for o in ops if o[0] == "nav"]

    direct = args_cli.only in ("banana", "egg")
    if direct:
        p0 = bpose if args_cli.only == "banana" else epose
        env.reset()
        chassis.set_pose(p0[0], p0[1], p0[2])
        env.step(torch.zeros(1, 16, device=env.device))
        print(f"[nav] 冒烟模式：直接摆到 {args_cli.only} 作业位 {np.round(p0, 3)}（跳过导航）", flush=True)
        bx, by, byaw = chassis.pose
        realign([bx, by, byaw], f"{args_cli.only}位")

    if args_cli.no_nav:
        ops = [o for o in ops if o[0] != "nav"]

    def refresh():
        """把 set_pose 后的相机/传感器状态刷到最新（不做 reset，货物保持）。"""
        env.step(torch.zeros(1, 16, device=env.device))
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.step_dt)

    _JITTER_SEED = 20261119
    _ep_rng = {"ep": None, "rng": np.random.default_rng(_JITTER_SEED)}
    def _rng_for(ep):
        # 每个回合用独立种子 → 分段续跑/换进程也得到同样的抖动序列
        if _ep_rng["ep"] != ep:
            _ep_rng["rng"] = np.random.default_rng(_JITTER_SEED + ep * 7919)
            _ep_rng["ep"] = ep
        return _ep_rng["rng"]

    def jitter(p, ep):
        if args_cli.pose_jitter_mm <= 0 and args_cli.pose_jitter_deg <= 0:
            return [float(p[0]), float(p[1]), float(p[2])]
        rng = _rng_for(ep)
        dx = rng.uniform(-args_cli.pose_jitter_mm, args_cli.pose_jitter_mm) / 1000.0
        dy = rng.uniform(-args_cli.pose_jitter_mm, args_cli.pose_jitter_mm) / 1000.0
        dyaw = math.radians(rng.uniform(-args_cli.pose_jitter_deg,
                                        args_cli.pose_jitter_deg))
        return [float(p[0]) + dx, float(p[1]) + dy, float(p[2]) + dyaw]

    nav_log["waypoints"] = {}
    campaigns, all_stages, t0 = [], [], time.time()

    for ep in range(args_cli.campaign_start,
                    args_cli.campaign_start + args_cli.campaign):
        ep_stages = []
        start_pose_taken = False
        print(f"\n████ 第 {ep}/{args_cli.campaign} 回合 ████", flush=True)
        # 每回合重新摆盘（货物回默认位）
        if args_cli.campaign > 1 or args_cli.no_nav:
            if args_cli.no_nav or direct:
                env.reset()
                first = ops[0][1]
                st = jitter(epose if first == "eggplant" else bpose, ep)
                chassis.set_pose(st[0], st[1], st[2])
                refresh()
                start_pose_taken = True
                print(f"[nav] （跳过导航）回合起点摆到{label[first]}作业位 "
                      f"({st[0]:.3f},{st[1]:.3f})", flush=True)

        total = len(ops)
        for idx, (kind, name, wps) in enumerate(ops, start=1):
            if kind == "nav":
                if not start_pose_taken:
                    print(f"\n[nav] === 阶段 {idx}/{total}  出生点 {spawn} → {name} ===", flush=True)
                    env.reset()
                    chassis.set_pose(spawn[0], spawn[1], spawn[2])
                    env.step(torch.zeros(1, 16, device=env.device))
                    start_pose_taken = True
                else:
                    print(f"\n[nav] === 阶段 {idx}/{total}  开往 {name} ===", flush=True)
                nav_log["waypoints"][f"{ep:02d}_{idx:02d}_{name}"] = wps
                legs = drive_path(env, chassis, wps, args_cli.drive_max_steps,
                                  recorder, f"≥{name}")
                nav_log["legs"] += legs
                px, py, pyaw = chassis.pose
                realign([px, py, pyaw], f"{name}实测")
                continue

            port, horizon, max_steps, side, park_pose = grasp_args[name]
            if args_cli.no_nav and idx > 1:
                # 换站必须走 reset+set_pose（只 set_pose 会留下陈旧的相机/根节点状态，
                # 模型看到的是上一个作业位的画面 → 首包动作错）
                station = jitter(epose if name == "eggplant" else bpose, ep)
                print(f"[nav] （跳过导航）直接摆到{label[name]}作业位 "
                      f"({station[0]:.3f},{station[1]:.3f})", flush=True)
                realign([station[0], station[1], station[2]], f"{label[name]}作业位")
            print(f"\n[nav] === 阶段 {idx}/{total}  夹{label[name]}（端口 {port}）===", flush=True)
            res = grasp_phase(env, name, port, horizon, max_steps, 0, recorder,
                              args_cli.out, args_cli.dump_every)
            if args_cli.park_mode == "pre":
                park_target = res["pre_deg"]          # 复位到抓取前的初始姿态
            else:
                park_target = [float(v) for v in park_pose.split(",")]
            res["park"] = park_arm(env, side, park_target, args_cli.park_steps, recorder)
            _o = object_pose(env, name)
            _c = object_pose(env, "crate")
            _d = float(np.linalg.norm(_o[:2] - _c[:2]))
            still = (name == "banana" and _d < 0.11 and _c[2] - 0.12 < _o[2] < _c[2] + 0.04) or \
                    (name == "eggplant" and _d < 0.12 and 0.54 < _o[2] < 0.70)
            res["post_park"] = {"dxy": _d, "z": float(_o[2]), "ok": bool(still)}
            print(f"[park] 复位后 {label[name]} 离盒心 {_d:.3f} m、z={_o[2]:.3f} → "
                  f"{'仍在盒内 ✅' if still else '已不在盒内 ❌'}", flush=True)
            ep_stages.append(res)
            all_stages.append(res)

        campaigns.append({"ep": ep, "stages": ep_stages})
        got = {s["object"]: bool(s["ok"]) for s in ep_stages}
        print(f"[campaign] 回合 {ep} 结果 {got}", flush=True)
        with open(os.path.join(args_cli.out, "campaign_partial.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"episodes": len(campaigns), "detail": campaigns},
                      f, ensure_ascii=False, indent=2)
        if args_cli.campaign > 1 and ep < args_cli.campaign_start + args_cli.campaign - 1:
            # 分母必须用**本次进程内实际记录的回合数**（len(campaigns)），不能用绝对回合号 ep：
            # 用 --campaign_start 续跑时 ep 从 8 开始，分母虚高会让成功率看着腰斩。
            n_ok = sum(1 for c in campaigns if all(st["ok"] for st in c["stages"]))
            n_all = len(campaigns)
            print(f"[campaign] 本次已跑 {n_all} 回合（绝对回合 {ep}）：整链成功 {n_ok}/{n_all} "
                  f"({n_ok / n_all * 100:.1f}%)", flush=True)

    # ── 汇总落盘 ──────────────────────────────────────────────────────────
    nav_log["final_pose"] = [float(v) for v in
                             [chassis.pose[0], chassis.pose[1], math.degrees(chassis.pose[2])]]
    nav_log["all_nav_ok"] = all(l["ok"] for l in nav_log["legs"])
    with open(os.path.join(args_cli.out, "nav_path.json"), "w", encoding="utf-8") as f:
        json.dump(nav_log, f, ensure_ascii=False, indent=2)

    def rate(key):
        n = sum(1 for c in campaigns if any(s["object"] == key and s["ok"] for s in c["stages"]))
        return n, len(campaigns)

    egg_n, tot = rate("eggplant")
    ban_n, _ = rate("banana")
    both_n = sum(1 for c in campaigns if c["stages"] and all(s["ok"] for s in c["stages"]))
    stats = {
        "episodes": len(campaigns),
        "eggplant": {"ok": egg_n, "rate": egg_n / max(tot, 1)},
        "banana": {"ok": ban_n, "rate": ban_n / max(tot, 1)},
        "both": {"ok": both_n, "rate": both_n / max(tot, 1)},
        "friction": os.environ.get("LEISAAC_GRASP_FRICTION", "1.2"),
        "order": args_cli.order,
        "egg_horizon": args_cli.egg_horizon,
        "banana_horizon": args_cli.banana_horizon,
        "no_nav": bool(args_cli.no_nav),
        "elapsed_min": round((time.time() - t0) / 60.0, 1),
        "episodes_detail": campaigns,
    }
    with open(os.path.join(args_cli.out, "campaign.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    summary = {"stages": all_stages, "nav_ok": nav_log["all_nav_ok"],
               "frames": recorder.idx if recorder.enabled else 0,
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(args_cli.out, "flow_result.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n══════════ 全流程汇总 ══════════", flush=True)
    for l in nav_log["legs"]:
        print(f"  导航 {l['tag']:<22} 残差 {l['res_mm']:6.2f} mm / {l['res_deg']:.3f}° "
              f"{'PASS' if l['ok'] else 'FAIL'}", flush=True)
    for c in campaigns:
        row = "  ".join(f"{s['object']}:{'✅' if s['ok'] else '❌'}({s['dxy']:.3f})"
                        for s in c["stages"])
        print(f"  回合 {c['ep']:02d}  {row}", flush=True)
    print(f"\n  茄子  成功 {egg_n}/{tot}  ({egg_n / max(tot, 1) * 100:.1f}%)", flush=True)
    print(f"  香蕉  成功 {ban_n}/{tot}  ({ban_n / max(tot, 1) * 100:.1f}%)", flush=True)
    print(f"  两件都入盒（整链） {both_n}/{tot}  ({both_n / max(tot, 1) * 100:.1f}%)", flush=True)
    print(f"  参数：摩擦 {stats['friction']} | 顺序 {args_cli.order} | "
          f"horizon 香蕉 {args_cli.banana_horizon} / 茄子 {args_cli.egg_horizon} | "
          f"跳过导航 {bool(args_cli.no_nav)} | 用时 {stats['elapsed_min']} min", flush=True)
    print(f"  结果汇总 → {os.path.join(args_cli.out, 'campaign.json')}", flush=True)

    env.close()
    return 0 if all(s["ok"] for s in all_stages) else 1


if __name__ == "__main__":
    raise SystemExit(main())
