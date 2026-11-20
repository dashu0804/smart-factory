#!/usr/bin/env python3
"""精确对齐：用 /odom 闭环把底盘开到目标位姿 (x, y, yaw)。

用途：Nav2 只能停到 2~4 cm / 0.5~0.7°，而策略要求 ≤1 cm / ≤0.2°。
本节点接在 Nav2 之后，做最后一段"毫米级"对接。

用法：
    python3 tools/align_to_pose.py --x 2.70 --y 0.95 --yaw 3.1416
    python3 tools/align_to_pose.py --x 2.70 --y 0.95 --yaw 3.1416 --tol_xy 0.002 --tol_yaw 0.002

退出码：0 = 达到 PASS 门槛；1 = 未达 PASS 门槛（收敛但残差超 4 mm/0.05° 也返回 1）；2 = 无 /odom 数据。
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Aligner(Node):
    def __init__(self, args):
        super().__init__("align_to_pose")
        self.args = args
        self.pose = None
        self.create_subscription(Odometry, args.odom_topic, self._on_odom, 10)
        self.pub = self.create_publisher(Twist, args.cmd_topic, 10)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def spin_once(self) -> None:
        rclpy.spin_once(self, timeout_sec=0.02)

    def cmd(self, vx: float, vy: float, wz: float) -> None:
        t = Twist()
        t.linear.x = float(vx)
        t.linear.y = float(vy)
        t.angular.z = float(wz)
        self.pub.publish(t)
        self.spin_once()

    def wait_pose(self, timeout: float = 10.0) -> bool:
        t0 = self.get_clock().now()
        while self.pose is None:
            self.spin_once()
            if (self.get_clock().now() - t0).nanoseconds / 1e9 > timeout:
                return False
        return True

    def rotate_to(self, target: float, tol: float, kp: float = 2.5, wmax: float = 0.6) -> bool:
        for _ in range(3000):
            if self.pose is None:
                self.spin_once()
                continue
            err = wrap(target - self.pose[2])
            if abs(err) < tol:
                break
            w = max(-wmax, min(wmax, kp * err))
            # 接近时逐级降速：0.08 → 0.03 → 0.012 rad/s
            # （原来只降到 0.08 rad/s，一个控制步 33 ms 就是 0.15°，
            #   这就是残差一直卡在 0.15° 的原因）
            if abs(err) < 0.02:
                w = max(-0.08, min(0.08, w))
            if abs(err) < 0.006:
                w = max(-0.03, min(0.03, w))
            if abs(err) < 0.002:
                w = max(-0.012, min(0.012, w))
            self.cmd(0.0, 0.0, w)
        self.cmd(0.0, 0.0, 0.0)
        for _ in range(20):
            self.spin_once()
        return abs(wrap(target - self.pose[2])) < max(tol * 5, 0.01)

    def translate_to(self, target_xy, tol: float, kp: float = 3.0, vmax: float = 0.15) -> bool:
        tx, ty = target_xy
        prev = None
        overshoots = 0
        for _ in range(4000):
            if self.pose is None:
                self.spin_once()
                continue
            dx, dy = tx - self.pose[0], ty - self.pose[1]
            if math.hypot(dx, dy) < tol:
                break
            # 世界坐标误差 → 本体坐标（vx 前 / vy 左）
            yaw = self.pose[2]
            vx_b = dx * math.cos(yaw) + dy * math.sin(yaw)
            vy_b = -dx * math.sin(yaw) + dy * math.cos(yaw)
            dist = math.hypot(dx, dy)
            # 分段限速：远处快、近处慢；最后 8 cm 再压一档，避免"顶到架子上还在给油"
            cap = vmax
            if dist < 0.08:
                cap = min(cap, 0.045)
            elif dist < 0.20:
                cap = min(cap, 0.09)
            vx = max(-cap, min(cap, kp * vx_b))
            vy = max(-cap, min(cap, kp * vy_b))
            # 过冲保护：误差向量与上一拍反向（已越过目标）→ 立刻停，交给下一轮收敛
            if prev is not None:
                dot = dx * prev[0] + dy * prev[1]
                if dot < 0.0 and dist > tol:
                    overshoots += 1
                    self.cmd(0.0, 0.0, 0.0)
                    for _ in range(6):
                        self.spin_once()
                    if overshoots >= 2:
                        break
                    prev = None
                    continue
            prev = (dx, dy)
            self.cmd(vx, vy, 0.0)
        self.cmd(0.0, 0.0, 0.0)
        for _ in range(20):
            self.spin_once()
        return math.hypot(tx - self.pose[0], ty - self.pose[1]) < max(tol * 5, 0.008)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, required=True)
    ap.add_argument("--y", type=float, required=True)
    ap.add_argument("--yaw", type=float, required=True, help="绝对朝向（弧度，0 = +X）")
    ap.add_argument("--tol_xy", type=float, default=0.003)
    ap.add_argument("--tol_yaw", type=float, default=0.0015, help="弧度，0.0015 ≈ 0.086°")
    ap.add_argument("--odom_topic", default="/odom")
    ap.add_argument("--out_json", default="", help="把最终位姿写成 JSON（供后续抓取阶段使用）")
    ap.add_argument("--cmd_topic", default="/cmd_vel")
    ap.add_argument("--rounds", type=int, default=2, help="转→平移 交替轮数")
    args, _ = ap.parse_known_args()

    rclpy.init()
    node = Aligner(args)
    if not node.wait_pose():
        print("[align] ✗ 10 秒内没收到 /odom", flush=True)
        return 2

    x0, y0, yaw0 = node.pose
    print(f"[align] 起始 ({x0:.3f}, {y0:.3f}, {math.degrees(yaw0):.2f}°) → "
          f"目标 ({args.x:.3f}, {args.y:.3f}, {math.degrees(args.yaw):.2f}°)", flush=True)

    ok = True
    for r in range(args.rounds):
        ok_rot = node.rotate_to(args.yaw, args.tol_yaw)
        ok_tra = node.translate_to((args.x, args.y), args.tol_xy)
        e_mm = math.hypot(args.x - node.pose[0], args.y - node.pose[1]) * 1000.0
        e_deg = math.degrees(abs(wrap(args.yaw - node.pose[2])))
        print(f"[align] 第 {r + 1} 轮：旋转{'✔' if ok_rot else '✗'} 平移{'✔' if ok_tra else '✗'} "
              f"误差 {e_mm:.1f} mm / {e_deg:.3f}°", flush=True)
        ok = ok_rot and ok_tra
        if ok:
            break

    x1, y1, yaw1 = node.pose
    e_mm = math.hypot(args.x - x1, args.y - y1) * 1000.0
    e_deg = math.degrees(abs(wrap(args.yaw - yaw1)))
    # 验收门槛：**默认 4 mm / 0.05°**（依据 11_现场运行/05 与 08 的收紧结论：
    # 香蕉 3.7 在 11.3 mm 偏差时首包动作塌缩、整回合抓空，4 mm 以内才是 40/40 的条件）。
    # 旧值 12 mm / 0.35° 会让"明显停歪"仍判 PASS，已废弃。
    # 应急可放宽：ALIGN_PASS_MM=12 ALIGN_PASS_DEG=0.35，但必须口头说明风险。
    pass_mm = float(os.environ.get("ALIGN_PASS_MM", "4.0"))
    pass_deg = float(os.environ.get("ALIGN_PASS_DEG", "0.05"))
    ok_pass = bool(e_mm <= pass_mm and e_deg <= pass_deg)
    print(f"[align] 结束：({x1:.4f}, {y1:.4f}, {math.degrees(yaw1):.3f}°)  "
          f"残差 {e_mm:.1f} mm / {e_deg:.3f}°  {'PASS' if ok_pass else 'FAIL'}", flush=True)
    if getattr(args, "out_json", ""):
        import json
        px, py, pyaw = float(x1), float(y1), float(yaw1)
        with open(args.out_json, "w") as f:
            json.dump({"x": px, "y": py, "yaw": pyaw, "err_mm": e_mm, "err_deg": e_deg,
                       "ok": ok_pass}, f)
        print(f"[align] 已写 {args.out_json}：x={px:.4f} y={py:.4f} yaw={pyaw:.4f}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok_pass else 1


if __name__ == "__main__":
    sys.exit(main())
