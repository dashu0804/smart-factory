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
parser.add_argument("--headless", dest="headless_flag", action="store_true", default=False)
parser.add_argument("--object", type=str, default="banana",
                    help="被操作物体名（banana / eggplant）；本脚本原为香蕉写死")
parser.add_argument("--strict_dxy", type=float, default=0.11, help="严格判据：横向阈值（米）")
parser.add_argument("--strict_zlo", type=float, default=None,
                    help="严格判据：高度下限（世界 z）；缺省 = 盒心 z-0.12")
parser.add_argument("--strict_zhi", type=float, default=None,
                    help="严格判据：高度上限（世界 z）；缺省 = 盒心 z-0.02")
parser.add_argument("--render_warmup", type=int, default=0,
                    help="reset 之后只渲染不推进物理的帧数（让抗锯齿历史收敛，不改变机械臂状态）")
parser.add_argument("--pose_list", type=str, default="",
                    help="逐局底盘位姿偏置文件，每行 dx,dy,dyaw_deg（米/米/度）；第 N 局取第 N 行")
parser.add_argument("--scripted_grip", action="store_true",
                    help="左夹爪改用状态机时序（张开→抓取→保持→释放），手臂仍由策略输出")
parser.add_argument("--reset_warmup", type=int, default=1,
                    help="reset 之后走多少步零动作热身（让渲染器抗锯齿历史收敛）")
parser.add_argument("--action_scale", type=float, default=1.0,
                    help="把模型输出动作乘以该系数再喂给环境（用于验证幅度偏大的假设）")
parser.add_argument("--strict", action="store_true", default=False,
                    help="严格成功判据：横向在盒内 + 高度低于盒沿且在盒底之上 + 物体基本静止")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # 策略要看三路相机，必须开
args_cli.headless = bool(args_cli.headless_flag)

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

if args_cli.reset_warmup < 0:  # 调试开关：热身步数传负数 = 关闭抗锯齿
    import carb  # noqa: E402
    carb.settings.get_settings().set("/rtx/post/aa/op", 0)
    print("[eval] 已尝试关闭抗锯齿 (/rtx/post/aa/op=0)", flush=True)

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


def drive_to_pose(env, chassis, goal, max_steps: int = 1600, tol_m: float = 0.012,
                  tol_deg: float = 0.35, record_dir: str = "", ep: int = 1,
                  record_offset: int = 0):
    """用底盘闭环把车开到 (x, y, yaw)：速度上限 0.12 m/s，接近目标自动降速。

    与 ROS 侧的 align_to_pose.py 同一套算法，只是直接调 ChassisController。
    """
    gx, gy, gyaw = float(goal[0]), float(goal[1]), float(goal[2])
    for k in range(int(max_steps)):
        x, y, yaw = chassis.pose
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        eyaw = math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))
        if dist < tol_m and abs(math.degrees(eyaw)) < tol_deg:
            break
        cap = 0.12
        if dist < 0.08:
            cap = 0.045
        elif dist < 0.20:
            cap = 0.09
        vx_b = max(-cap, min(cap, 3.0 * (dx * math.cos(yaw) + dy * math.sin(yaw))))
        vy_b = max(-cap, min(cap, 3.0 * (-dx * math.sin(yaw) + dy * math.cos(yaw))))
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
    print(f"[drive] 停放区 ({gx:.2f}, {gy:.2f}) → 实际 ({x:.4f}, {y:.4f}, {math.degrees(yaw):.2f}°) "
          f"残差 {d*1000:.1f} mm / {e:.2f}°  {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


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

    for ep in range(1, args_cli.episodes + 1):
        obs, _ = env.reset()
        _px, _py, _pyaw = args_cli.start_x, args_cli.start_y, args_cli.start_yaw
        if args_cli.pose_list:
            _rows = [r for r in open(args_cli.pose_list, encoding="utf-8").read().splitlines()
                     if r.strip() and not r.strip().startswith("#")]
            _k = min(ep - 1, len(_rows) - 1)
            _dx, _dy, _dyaw = [float(v) for v in _rows[_k].split(",")[:3]]
            _px, _py = args_cli.start_x + _dx, args_cli.start_y + _dy
            _pyaw = args_cli.start_yaw + math.radians(_dyaw)
            print(f"[eval] 位姿偏置 ep{ep}：dx={_dx*1000:+.1f}mm dy={_dy*1000:+.1f}mm dyaw={_dyaw:+.2f}°"
                  f" → ({_px:.4f}, {_py:.4f}, {math.degrees(_pyaw):.3f}°)", flush=True)
        chassis.set_pose(_px, _py, _pyaw)
        # 摆好底盘后走一个零动作步，让观测刷新（零增量 = 保持当前位姿）
        if args_cli.render_warmup > 0:
            from isaaclab.sim import SimulationContext
            _sim = SimulationContext.instance()
            for _ in range(args_cli.render_warmup):
                _sim.render()
        for _ in range(max(1, args_cli.reset_warmup)):
            obs, _, _, _, _ = env.step(torch.zeros(1, 16, device=env.device))

        if args_cli.prime_npz:
            prime = np.load(args_cli.prime_npz)
            for k in range(prime.shape[0]):
                a = torch.from_numpy(np.asarray(prime[k], dtype=np.float32)).unsqueeze(0).to(env.device)
                obs, _, _, _, _ = env.step(a)
            print(f"[eval] 已用 {prime.shape[0]} 步示范动作热身（打破静止死锁）", flush=True)

        _o = obs["policy"] if "policy" in obs else obs
        import os as _os
        _os.makedirs("/tmp/imgcmp", exist_ok=True)
        _m = {}
        for _k in CAMERAS:
            if _k not in _o:
                continue
            _vv = _o[_k]
            _vv = _vv[0].cpu().numpy() if torch.is_tensor(_vv) else np.asarray(_vv)
            Image.fromarray(np.asarray(_vv, dtype=np.uint8)).save(f"/tmp/imgcmp/ep{ep}_{_k}.png")
            _v = _o[_k]
            _v = _v[0].cpu().numpy() if torch.is_tensor(_v) else np.asarray(_v)
            _m[_k] = round(float(_v.mean()), 1)
        print(f"[eval] 相机均值 {_m}", flush=True)

        crate0 = object_pose(env, "crate")
        OBJ = args_cli.object
        banana0 = object_pose(env, OBJ)
        print(
            f"\n[eval] === episode {ep}/{args_cli.episodes} ===\n"
            f"[eval] 初始 {OBJ} {np.round(banana0, 3)}  收纳盒 {np.round(crate0, 3)}",
            flush=True,
        )

        main._gphase, main._gcnt = 0, 0
        chunk = None
        traj = []
        best_z = -1e9
        parked = False
        park_cnt = 0
        for step in range(args_cli.max_steps):
            if args_cli.record_dir and step % 3 == 0:
                _rec = os.path.join(args_cli.record_dir, f"ep{ep}")
                os.makedirs(_rec, exist_ok=True)
                _o2 = obs["policy"] if "policy" in obs else obs
                for _c in CAMERAS:
                    if _c not in _o2:
                        continue
                    _im = _o2[_c]
                    _im = _im[0].cpu().numpy() if torch.is_tensor(_im) else np.asarray(_im)
                    Image.fromarray(np.asarray(_im, dtype=np.uint8)).save(
                        os.path.join(_rec, f"{_c}_{step:05d}.png"))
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
                    bn = env.scene[OBJ].data.root_pos_w[0].cpu().numpy()
                    la = env.scene["left_arm"]
                    lj = np.degrees(la.data.joint_pos[0].cpu().numpy())
                    _g = float(lj[5])
                    print(f"[dbg2] step {step:4d} 左夹爪={_g:6.1f}° 左臂pan={lj[0]:6.1f} lift={lj[1]:6.1f} "
                          f"elbow={lj[2]:6.1f} wflex={lj[3]:6.1f} 夹爪动作={float(chunk[0,7]):+.4f} "
                          f"茄子z={float(bn[2]):.3f}", flush=True)
                    bn = env.scene[OBJ].data.root_pos_w[0].cpu().numpy()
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
            if args_cli.scripted_grip:
                la = env.scene["left_arm"]
                ee_l = la.data.body_pos_w[0, la.find_bodies("gripper")[0][0]].cpu().numpy()
                obj_p = env.scene[OBJ].data.root_pos_w[0].cpu().numpy()
                crate_p = crate0
                gdeg = float(np.degrees(la.data.joint_pos[0, 5].cpu()))
                d_obj = float(np.linalg.norm(ee_l - obj_p))
                d_box = float(np.linalg.norm(obj_p[:2] - crate_p[:2]))
                gph = getattr(main, "_gphase", 0)
                gcnt = getattr(main, "_gcnt", 0)
                g_act = None                      # None = 用策略自己的输出
                if gph == 0:                      # 接近：完全交给策略
                    if d_obj < 0.070:
                        gph, gcnt = 1, 0
                elif gph == 1:                    # 张开（贴近后）
                    g_act = +0.15 if gdeg < 70 else 0.0
                    gcnt += 1
                    if gdeg >= 68 or gcnt >= 25:
                        gph, gcnt = 2, 0
                elif gph == 2:                    # 闭合抓取
                    g_act = -0.05 if gdeg > 3 else 0.0
                    gcnt += 1
                    if gcnt >= 35:
                        gph, gcnt = 3, 0
                elif gph == 3:                    # 夹住搬运
                    g_act = 0.0
                    if obj_p[2] > 0.70 and d_box < 0.09:
                        gph, gcnt = 4, 0
                elif gph == 4:                    # 释放
                    g_act = +0.15 if gdeg < 75 else 0.0
                    gcnt += 1
                    if gcnt >= 35:
                        gph, gcnt = 5, 0
                else:
                    g_act = 0.0
                main._gphase, main._gcnt = gph, gcnt
                if g_act is not None:
                    act = np.array(act, dtype=np.float32).copy()
                    act[7] = g_act
            if args_cli.action_scale != 1.0:
                act = np.asarray(act, dtype=np.float32) * args_cli.action_scale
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
                        os.path.join(_rec, f"{cam}_{step:05d}.png")
                    )

            banana = object_pose(env, OBJ)
            traj.append(banana.copy())
            best_z = max(best_z, float(banana[2]))

            # 判定"已放进盒内"→ 用固定轨迹复位（不再等策略自己慢慢退）
            if args_cli.park and (not parked) and step > 0:
                _d = float(np.linalg.norm(banana[:2] - crate0[:2]))
                # 必须"已经落进盒底"才算成功：高度在盒沿以下（搬运途中经过盒子上方不算），
                # 且连续 5 步都满足，避免抖动误触发
                # 判成功要更严：横向在盒内 + 高度低于盒沿 + 香蕉基本静止（说明已脱手落稳）
                try:
                    _bv = float(np.linalg.norm(env.scene[OBJ].data.root_lin_vel_w[0, :3].cpu().numpy()))
                except Exception:
                    _bv = 0.0
                _low = crate0[2] - 0.12 < banana[2] < crate0[2] - 0.02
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
                        record_offset=step + 1,
                    )
                    if args_cli.drive_park:
                        goal = [float(v) for v in args_cli.park_goal.split(",")]
                        assert len(goal) == 3, "--park_goal 需要 3 个数 x,y,yaw"
                        drive_to_pose(
                            env, chassis, goal, args_cli.drive_max_steps,
                            record_dir=args_cli.record_dir, ep=ep,
                            record_offset=step + 1 + args_cli.park_steps,
                        )
                    break
            if args_cli.dump_every and step % args_cli.dump_every == 0:
                d = np.linalg.norm(banana[:2] - crate0[:2])
                print(
                    f"[eval] ep{ep} step {step:4d} {OBJ} {np.round(banana, 3)} 离盒心 {d:.3f} m 峰值z {best_z:.3f}",
                    flush=True,
                )
            if bool(term[0]) or bool(trunc[0]):
                print(f"[eval] 终止于 step {step}", flush=True)
                break

        banana = object_pose(env, OBJ)
        dxy = float(np.linalg.norm(banana[:2] - crate0[:2]))
        if getattr(args_cli, "strict", False):
            _v = 0.0
            try:
                _v = float(np.linalg.norm(env.scene[OBJ].data.root_lin_vel_w[0, :3].cpu().numpy()))
            except Exception:
                pass
            _zlo = args_cli.strict_zlo if args_cli.strict_zlo is not None else crate0[2] - 0.12
            _zhi = args_cli.strict_zhi if args_cli.strict_zhi is not None else crate0[2] - 0.02
            _low = _zlo < banana[2] < _zhi
            inside = bool(dxy < args_cli.strict_dxy and _low and _v < 0.10)
            print(f"[eval] 严格判据：横向 {dxy:.3f} m（<{args_cli.strict_dxy}）｜ 高度 {banana[2]:.3f}"
                  f"（{_zlo:.3f}~{_zhi:.3f}）｜ 速度 {_v:.3f} m/s", flush=True)
        else:
            inside = bool(dxy < 0.13 and banana[2] > crate0[2] - 0.10)
        print(
            f"[eval] ep{ep} 结束：{OBJ} {np.round(banana, 3)}  离盒心 {dxy:.3f} m  "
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
