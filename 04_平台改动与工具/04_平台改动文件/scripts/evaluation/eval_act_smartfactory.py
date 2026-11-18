#!/usr/bin/env python3
"""在 LeIsaac SmartFactory 里跑训练好的 ACT 策略（16 维键盘 IK 动作）。

⚠️ 为什么不用 `policy_inference.py --policy_type local-act`：
   平台自带的 local-act 路径假设动作是 **12 维关节空间**（会把模型输出从
   "电机量值" 反变换回弧度）。本任务的数据是 bi-keyboard 采的 **16 维 IK 位姿增量**
   （转换脚本对 dim!=12 的动作"原样存、不转换"），套那套反变换会直接算错。
   所以这里**把模型输出的 16 维原样喂给 env.step()**。

用法（Isaac Sim 的 python）：
    ~/isaac-sim-6.0.1/python.sh scripts/evaluation/eval_act_smartfactory.py \
        --headless --episodes 3 --max_steps 900 \
        --start_x 2.70 --start_y 0.95 --start_yaw 3.1416

依赖：先用 lerobot 环境起策略服务端（另一个进程）：
    ~/miniconda3/envs/leisaac-lerobot-sim/bin/python \
        scripts/evaluation/act_action_server.py --checkpoint_path <ckpt> --port 5556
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

# ── 让 `leisaac` 包可 import（不依赖 editable 安装）────────────────────────────
_p = os.path.dirname(os.path.abspath(__file__))
while _p != os.path.dirname(_p):
    if os.path.isdir(os.path.join(_p, "source", "leisaac")):
        sys.path.insert(0, os.path.join(_p, "source", "leisaac"))
        break
    _p = os.path.dirname(_p)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="Evaluate an ACT policy in LeIsaac SmartFactory.")
parser.add_argument("--task", type=str, default="LeIsaac-SmartFactory-v0")
parser.add_argument("--host", type=str, default="127.0.0.1")
parser.add_argument("--port", type=int, default=5556)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--max_steps", type=int, default=900, help="每条 episode 最多控制步（30 Hz）")
parser.add_argument("--horizon", type=int, default=20, help="每收到一个 chunk 连续执行多少步")
parser.add_argument("--start_x", type=float, default=2.70)
parser.add_argument("--start_y", type=float, default=0.95)
parser.add_argument("--start_yaw", type=float, default=math.pi)
parser.add_argument("--out", type=str, default="/home/y7000/eval_act_sf")
parser.add_argument("--dump_every", type=int, default=30, help="每 N 步打印一次状态")
parser.add_argument("--save_frames", action="store_true", help="保存首尾 front 相机帧用于肉眼检查")
parser.add_argument(
    "--record_dir",
    type=str,
    default="",
    help="把每一步的三路相机存成 PNG（front / left_wrist / right_wrist），用于事后拼视频",
)
parser.add_argument("--slowmo", type=float, default=0.0, help="每步额外 sleep 的秒数（开窗口看时放慢用）")
parser.add_argument(
    "--prime_npz",
    type=str,
    default=None,
    help="(K,16) 动作数组；策略接管前先执行这几步，用来打破'起点静止→策略一直判静止'的死锁",
)
parser.add_argument("--debug", action="store_true", help="打印每包动作幅度与右臂关节角")
parser.add_argument(
    "--park",
    action="store_true",
    help="判定成功后，用固定轨迹把右臂复位到示范的收尾位姿（不再靠策略自己退）",
)
parser.add_argument(
    "--park_pose",
    type=str,
    default="6.5,10.0,-75.6,91.4,-1.5,93.6",
    help="复位目标：right_arm 六个关节角（度），顺序 pan,lift,elbow,wflex,wroll,gripper",
)
parser.add_argument("--park_steps", type=int, default=45, help="复位用多少控制步走完（30 Hz，45 步=1.5 s）")
parser.add_argument("--drive_park", action="store_true", default=False,
                    help="复位后继续把车开到停放区（省掉一次仿真重启）")
parser.add_argument("--park_goal", type=str, default="3.55,2.55,1.5708",
                    help="停放区目标 x,y,yaw（世界坐标）")
parser.add_argument("--drive_max_steps", type=int, default=1600)
parser.add_argument("--drive_waypoints", type=str, default="",
                    help="折线航点，分号分隔的 x,y,yaw；给出后按航点逐段行驶（避免直线穿过货架）")
parser.add_argument("--drive_first", action="store_true", default=False,
                    help="先让车从出生点自己开到作业位（start_x/y/yaw），全过程录帧，再开始抓取")
parser.add_argument("--spawn", type=str, default="0.45,2.55,0.0",
                    help="--drive_first 的出生点 x,y,yaw（世界坐标）")
parser.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # 策略要看三路相机，必须开
args_cli.headless = bool(args_cli.headless_flag)

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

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
JOINT_ORDER = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
from leisaac.utils.sim_modes import ensure_observations  # noqa: E402

CAMERAS = ("front", "left_wrist", "right_wrist")


class ActClient:
    """TCP 客户端：发三路图 + state，收 (chunk, 16) 动作。"""

    def __init__(self, host: str, port: int, timeout: float = 120.0):
        self.sock = socket.socket()
        self.sock.settimeout(timeout)
        self.sock.connect((host, port))
        self._f = self.sock.makefile("rb")

    def infer(self, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        payload = {}
        for k, img in images.items():
            buf = io.BytesIO()
            Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="PNG")
            payload[k] = base64.b64encode(buf.getvalue()).decode()
        req = json.dumps({"images": payload, "state": np.asarray(state).reshape(-1).tolist()}) + "\n"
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


def obs_to_request(obs: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """把 env 的 policy 观测组转成 (三路 uint8 图, 12 维 state)。"""
    images = {}
    for k in CAMERAS:
        img = obs[k]
        if isinstance(img, torch.Tensor):
            img = img[0].cpu().numpy()
        images[k] = np.asarray(img, dtype=np.uint8)

    def _conv(key: str) -> np.ndarray:
        # ★ 必须和 `scripts/convert/hdf5_to_lerobot_v3.py` 的 state 换算完全一致：
        #   那里是 `(rad - radians(j_lo)) / radians(j_hi - j_lo) * (m_hi - m_lo) + m_lo`。
        #   而 `leisaac.utils.robot_utils.convert_leisaac_action_to_lerobot` 把"弧度"直接减
        #   "度"再除以"度"（单位混用），静止位姿附近两边恰好都等于 5.26 看不出问题，
        #   一旦关节转动超过 ~10° 就差了 20~50 倍 → 策略拿到的是分布外的 state。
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


RIGHT_ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def park_arm(env, target_deg, steps: int, record_dir: str = "", ep: int = 1, record_offset: int = 0):
    """绕开策略，直接把右臂关节目标线性拉到 `target_deg`（度），物理照常步进。

    为什么要绕开：策略本身也会"回撤"，但实测只有示范的 1/7 速度（0.14°/帧 vs 2°/帧），
    700 步跑完还差一大截。这里用固定轨迹，1.5 s 精确到位。
    """
    arm = env.scene["right_arm"]
    ids = arm.find_joints(RIGHT_ARM_JOINTS)[0]
    cur = arm.data.joint_pos[0, ids].clone()
    tgt = torch.tensor([math.radians(d) for d in target_deg], device=env.device, dtype=cur.dtype)
    for k in range(steps):
        alpha = (k + 1) / float(steps)
        cmd = cur + (tgt - cur) * alpha
        arm.set_joint_position_target(cmd.unsqueeze(0), joint_ids=ids)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.step_dt)
        if record_dir:
            rec = os.path.join(record_dir, f"ep{ep}")
            os.makedirs(rec, exist_ok=True)
            for cam in ("front", "right_wrist", "left_wrist"):
                try:
                    img = env.scene.sensors[cam].data.output["rgb"][0].cpu().numpy().astype(np.uint8)
                    Image.fromarray(img).save(os.path.join(rec, f"{cam}_{record_offset + k:05d}.png"))
                except Exception:
                    break
    final = arm.data.joint_pos[0, ids].cpu().numpy()
    err = np.abs(np.degrees(final) - np.asarray(target_deg, dtype=np.float64))
    print(
        f"[park] 复位完成 关节(deg)={np.round(np.degrees(final), 1).tolist()} "
        f"最大误差={err.max():.1f}°",
        flush=True,
    )
    return final


def drive_to_pose(env, chassis, goal, max_steps: int = 1600, tol_m: float = 0.004,
                  tol_deg: float = 0.05, record_dir: str = "", ep: int = 1,
                  record_offset: int = 0):
    """用底盘闭环把车开到 (x, y, yaw)：两段式（粗调 0.12 m/s → 精调 0.015 m/s）。

    与 ROS 侧的 align_to_pose.py 同一套算法，只是直接调 ChassisController。
    末段必须压到毫米级——策略模型对停车误差很敏感（1 cm 就可能抓空）。
    """
    gx, gy, gyaw = float(goal[0]), float(goal[1]), float(goal[2])
    for k in range(int(max_steps)):
        x, y, yaw = chassis.pose
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        eyaw = math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))
        if dist < tol_m and abs(math.degrees(eyaw)) < tol_deg:
            break
        # 分段限速：远处快、近处很慢，避免冲过头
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
        if record_dir and k % 3 == 0:
            images, _ = obs_to_request(obs_k["policy"])
            _rec = os.path.join(record_dir, f"ep{ep}")
            os.makedirs(_rec, exist_ok=True)
            for cam, im in images.items():
                Image.fromarray(im).save(
                    os.path.join(_rec, f"{cam}_{record_offset + k:05d}.png"))
    x, y, yaw = chassis.pose
    d = math.hypot(gx - x, gy - y)
    e = math.degrees(abs(math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))))
    ok = bool(d <= tol_m and e <= tol_deg)
    print(f"[drive] 目标 ({gx:.3f}, {gy:.3f}, {math.degrees(gyaw):.1f}°) → 实际 "
          f"({x:.4f}, {y:.4f}, {math.degrees(yaw):.3f}°) "
          f"残差 {d*1000:.2f} mm / {e:.3f}°  {'PASS' if ok else 'FAIL'}", flush=True)
    return ok, k


def drive_path(env, chassis, points, max_steps_per_leg: int = 1600,
               record_dir: str = "", ep: int = 1, record_offset: int = 0):
    """沿航点折线行驶：points = [(x,y,yaw), ...]（第一点是当前位置的目标）。

    直线直达会从货架中间穿过去（车是运动学闭环、不做避障规划），所以必须给折线航点：
    先沿走廊开到与柜子齐平的 x，再右转贴到柜子前面，再右转正对柜子，最后微调。
    """
    used = 0
    all_ok = True
    for i, pt in enumerate(points, start=1):
        ok, steps = drive_to_pose(env, chassis, pt, max_steps_per_leg,
                                  record_dir=record_dir, ep=ep,
                                  record_offset=record_offset + used)
        print(f"[drive] 第 {i}/{len(points)} 段航点完成（{steps} 步）", flush=True)
        used += steps
        all_ok = all_ok and ok
    return all_ok, used


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=1)
    env_cfg.use_teleop_device("bi-keyboard")  # ← 16 维 IK 动作，必须和训练数据一致
    ensure_observations(env_cfg)  # 三路相机 + 关节观测（任务本身 observations 是空的）
    env_cfg.seed = 0
    env_cfg.episode_length_s = 1e6  # 由 --max_steps 控制长度
    env_cfg.recorders = None
    for name in ("time_out", "success"):
        if hasattr(env_cfg.terminations, name):
            setattr(env_cfg.terminations, name, None)

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    chassis = ChassisController(env)
    client = ActClient(args_cli.host, args_cli.port)

    print(f"[eval] 连接策略服务端 {args_cli.host}:{args_cli.port} ✔", flush=True)
    print(f"[eval] 起始位姿 x={args_cli.start_x} y={args_cli.start_y} yaw={args_cli.start_yaw}", flush=True)

    os.makedirs(args_cli.out, exist_ok=True)
    results = []

    # ── 可选的"第一段"：从出生点自己开到作业位，全过程录帧 ──────────────
    rec_base = 0
    if args_cli.drive_first:
        spawn = [float(v) for v in args_cli.spawn.split(",")]
        assert len(spawn) == 3, "--spawn 需要 3 个数 x,y,yaw"
        goal = [args_cli.start_x, args_cli.start_y, args_cli.start_yaw]
        obs, _ = env.reset()
        chassis.set_pose(spawn[0], spawn[1], spawn[2])
        obs, _, _, _, _ = env.step(torch.zeros(1, 16, device=env.device))
        print(f"[eval] 出生点 {spawn} → 开车到作业位 {goal}", flush=True)
        if args_cli.drive_waypoints.strip():
            pts = []
            for seg in args_cli.drive_waypoints.split(";"):
                seg = seg.strip()
                if not seg:
                    continue
                v = [float(t) for t in seg.split(",")]
                assert len(v) == 3, f"航点格式应为 x,y,yaw：{seg}"
                pts.append(v)
            print(f"[eval] 折线航点 {len(pts)} 个：{pts}", flush=True)
            drive_path(env, chassis, pts, args_cli.drive_max_steps,
                       record_dir=args_cli.record_dir, ep=1, record_offset=0)
        else:
            drive_to_pose(env, chassis, goal, args_cli.drive_max_steps,
                          record_dir=args_cli.record_dir, ep=1, record_offset=0)
        x, y, yaw = chassis.pose
        print(f"[eval] 实测落点 x={x:.6f} y={y:.6f} yaw={math.degrees(yaw) if abs(yaw) <= math.pi else yaw:.6f}",
              flush=True)
        args_cli.start_x, args_cli.start_y, args_cli.start_yaw = float(x), float(y), float(yaw)
        rec_base = int(args_cli.drive_max_steps)  # 抓取帧接着编号，避免覆盖开车帧
        # 关键：速度闭环开车后，相机/传感器世界位姿没有跟着刷新（观测会变成歪的），
        # 必须 env.reset() + set_pose(实测位姿) 重新对齐一次——与常规评测路径完全一致。
        obs, _ = env.reset()
        chassis.set_pose(float(x), float(y), float(yaw))
        obs, _, _, _, _ = env.step(torch.zeros(1, 16, device=env.device))  # 刷新观测
        kept_obs = obs

    for ep in range(1, args_cli.episodes + 1):
        if args_cli.drive_first and ep == 1:
            obs = kept_obs  # 保留第一段开过来的结果，不再复位移位
        else:
            obs, _ = env.reset()
            chassis.set_pose(args_cli.start_x, args_cli.start_y, args_cli.start_yaw)
        # 摆好底盘后走一个零动作步，让观测刷新（零增量 = 保持当前位姿）
        obs, _, _, _, _ = env.step(torch.zeros(1, 16, device=env.device))

        if args_cli.prime_npz:
            prime = np.load(args_cli.prime_npz)
            for k in range(prime.shape[0]):
                a = torch.from_numpy(np.asarray(prime[k], dtype=np.float32)).unsqueeze(0).to(env.device)
                obs, _, _, _, _ = env.step(a)
            print(f"[eval] 已用 {prime.shape[0]} 步示范动作热身（打破静止死锁）", flush=True)

        crate0 = object_pose(env, "crate")
        banana0 = object_pose(env, "banana")
        print(
            f"\n[eval] === episode {ep}/{args_cli.episodes} ===\n"
            f"[eval] 初始 香蕉 {np.round(banana0, 3)}  收纳盒 {np.round(crate0, 3)}",
            flush=True,
        )

        chunk = None
        traj = []
        best_z = -1e9
        parked = False
        park_cnt = 0
        for step in range(args_cli.max_steps):
            if step % args_cli.horizon == 0:
                images, state = obs_to_request(obs["policy"])
                chunk = client.infer(images, state)
                if step == 0:
                    print(
                        f"[eval] 首包动作 shape={chunk.shape} 范围 [{chunk.min():.3f}, {chunk.max():.3f}]",
                        flush=True,
                    )
                if args_cli.debug:
                    ra = env.scene["right_arm"]
                    rj = ra.data.joint_pos[0].cpu().numpy()
                    ee_i = ra.find_bodies("gripper")[0][0]
                    ee = ra.data.body_pos_w[0, ee_i].cpu().numpy()
                    bn = env.scene["banana"].data.root_pos_w[0].cpu().numpy()
                    print(
                        f"[dbg] step {step:4d} chunk|a|max={float(np.abs(chunk).max()):.4f}"
                        f" 右臂(deg) {np.round(np.degrees(rj), 1).tolist()}"
                        f" EE={np.round(ee, 3).tolist()} 香蕉={np.round(bn, 3).tolist()}"
                        f" 间距={float(np.linalg.norm(ee - bn)):.3f}m",
                        flush=True,
                    )
                    print(f"[eval] 发送的 state = {np.round(state, 2).tolist()}", flush=True)
                if args_cli.save_frames and step == 0:
                    for cam, im in images.items():
                        Image.fromarray(im).save(os.path.join(args_cli.out, f"ep{ep}_{cam}_start.png"))
                    np.savez(
                        os.path.join(args_cli.out, f"ep{ep}_obs0.npz"),
                        state=state,
                        **{f"img_{c}": v for c, v in images.items()},
                    )

            act = chunk[step % args_cli.horizon]
            action = torch.from_numpy(np.asarray(act, dtype=np.float32)).unsqueeze(0).to(env.device)
            obs, _, term, trunc, _ = env.step(action)

            # 开窗口时刷新 Kit 界面事件循环，否则视口会“卡住”不重绘
            if not args_cli.headless:
                simulation_app.update()
                if args_cli.slowmo > 0:
                    import time

                    time.sleep(args_cli.slowmo)

            if args_cli.record_dir:
                _rec = os.path.join(args_cli.record_dir, f"ep{ep}")
                os.makedirs(_rec, exist_ok=True)
                for cam in CAMERAS:
                    _img = obs["policy"][cam]
                    if isinstance(_img, torch.Tensor):
                        _img = _img[0].cpu().numpy()
                    Image.fromarray(np.asarray(_img, dtype=np.uint8)).save(
                        os.path.join(_rec, f"{cam}_{rec_base + step:05d}.png")
                    )

            banana = object_pose(env, "banana")
            traj.append(banana.copy())
            best_z = max(best_z, float(banana[2]))

            # 判定"已放进盒内"→ 用固定轨迹复位（不再等策略自己慢慢退）
            if args_cli.park and (not parked) and step > 0:
                _d = float(np.linalg.norm(banana[:2] - crate0[:2]))
                # 必须"已经落进盒底"才算成功：高度在盒沿以下（搬运途中经过盒子上方不算），
                # 且连续 5 步都满足，避免抖动误触发
                # 判成功要更严：横向在盒内 + 高度低于盒沿 + 香蕉基本静止（说明已脱手落稳）
                try:
                    _bv = float(np.linalg.norm(env.scene["banana"].data.root_lin_vel_w[0, :3].cpu().numpy()))
                except Exception:
                    _bv = 0.0
                _low = crate0[2] - 0.12 < banana[2] < crate0[2] + 0.04  # 盒内落底 ≈ 盒心 z（+0.01）
                _still = _bv < 0.10
                _in_box = bool(_d < 0.11 and _low and _still)
                park_cnt = park_cnt + 1 if _in_box else 0
                if park_cnt >= 5:
                    parked = True
                    target = [float(v) for v in args_cli.park_pose.split(",")]
                    assert len(target) == 6, "--park_pose 需要 6 个数（度）"
                    print(f"[park] step {step} 判定成功，开始复位到 {target}", flush=True)
                    park_arm(
                        env,
                        target,
                        args_cli.park_steps,
                        record_dir=args_cli.record_dir,
                        ep=ep,
                        record_offset=rec_base + step + 1,
                    )
                    if args_cli.drive_park:
                        goal = [float(v) for v in args_cli.park_goal.split(",")]
                        assert len(goal) == 3, "--park_goal 需要 3 个数 x,y,yaw"
                        drive_to_pose(
                            env, chassis, goal, args_cli.drive_max_steps,
                            record_dir=args_cli.record_dir, ep=ep,
                            record_offset=rec_base + step + 1 + args_cli.park_steps,
                        )
                    break
            if args_cli.dump_every and step % args_cli.dump_every == 0:
                d = np.linalg.norm(banana[:2] - crate0[:2])
                print(
                    f"[eval] ep{ep} step {step:4d} 香蕉 {np.round(banana, 3)} 离盒心 {d:.3f} m 峰值z {best_z:.3f}",
                    flush=True,
                )
            if bool(term[0]) or bool(trunc[0]):
                print(f"[eval] 终止于 step {step}", flush=True)
                break

        banana = object_pose(env, "banana")
        dxy = float(np.linalg.norm(banana[:2] - crate0[:2]))
        inside = bool(dxy < 0.13 and banana[2] > crate0[2] - 0.10)
        print(
            f"[eval] ep{ep} 结束：香蕉 {np.round(banana, 3)}  离盒心 {dxy:.3f} m  "
            f"峰值 z {best_z:.3f}  {'✅ 在盒内' if inside else '❌ 未入盒'}",
            flush=True,
        )
        if args_cli.save_frames:
            images, _ = obs_to_request(obs["policy"])
            Image.fromarray(images["front"]).save(os.path.join(args_cli.out, f"ep{ep}_front_end.png"))

        results.append({"episode": ep, "inside": inside, "dxy": dxy, "final": banana, "peak_z": best_z,
                        "traj": np.stack(traj)})

    n_ok = sum(1 for r in results if r["inside"])
    print(f"\n[eval] 成功率 {n_ok}/{len(results)} = {n_ok / max(len(results), 1):.1%}", flush=True)
    np.savez(
        os.path.join(args_cli.out, "eval_result.npz"),
        **{f"traj_ep{r['episode']}": r["traj"] for r in results},
        success=np.array([r["inside"] for r in results]),
    )
    print(f"[eval] 轨迹已存 {os.path.join(args_cli.out, 'eval_result.npz')}", flush=True)

    client.close()
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
