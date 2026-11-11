"""分析采集数据里的"夹爪/香蕉"行为：找到了多少帧在猛夹、跳动多大、香蕉是否被挤飞。

用法:
    python3 analyze_grip.py <hdf5> [--demos 15,17,23]

输出每条 demo 一段：
    frames / success / 夹爪角范围 / 闭爪命令分布 / 香蕉抬高 / 最大单帧跳动 / 抖动次数
"""
import argparse

import h5py
import numpy as np


def load(f, d):
    g = f[f"data/{d}"]
    jp = g["obs/right_joint_pos"][:]          # (N,6) rad，第 5 列 = gripper
    act = g["actions"][:]                     # (N,16)，第 15 列 = 右夹爪增量
    bp = g["states/rigid_object/banana/root_pose"][:]   # (N,7) m/四元数
    ep = g["states/rigid_object/eggplant/root_pose"][:]
    return jp, act, bp, ep, dict(g.attrs)


def analyze(path, only=None):
    f = h5py.File(path, "r")
    demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
    rows = []
    for d in demos:
        if only and d not in only:
            continue
        jp, act, bp, ep, at = load(f, d)
        n = len(jp)
        grip = np.rad2deg(jp[:, 5])
        cmd = act[:, 15]
        bz = bp[:, 2]
        bxy = bp[:, :2]
        # 单帧最大跳动（香蕉被挤飞/抽搐的直接指标）
        jump = np.linalg.norm(np.diff(bp[:, :3], axis=0), axis=1) if n > 1 else np.zeros(1)
        # 抖：位置前后两帧方向反复（高频来回）
        accel = np.abs(np.diff(bz, 2)) if n > 2 else np.zeros(1)
        rows.append(
            dict(
                demo=d, n=n, succ=at.get("success", None),
                grip_min=grip.min(), grip_max=grip.max(),
                close_cmd_min=cmd.min(),
                n_close=int((cmd < -0.005).sum()),
                lift=bz.max() - 0.604,
                jump_max=jump.max() if len(jump) else 0.0,
                n_jump=int((jump > 0.03).sum()),
                accel_max=accel.max() if len(accel) else 0.0,
            )
        )
    f.close()

    print(f"{'demo':8} {'帧':>4} {'succ':>5} {'夹爪min':>7} {'夹爪max':>7} "
          f"{'闭爪步长':>8} {'闭爪帧':>6} {'抬高cm':>7} {'最大跳动cm':>9} {'跳>3cm':>6} {'抖动max':>7}")
    for r in rows:
        print(f"{r['demo']:8} {r['n']:4d} {str(r['succ']):>5} {r['grip_min']:7.1f} {r['grip_max']:7.1f} "
              f"{r['close_cmd_min']:8.3f} {r['n_close']:6d} {r['lift']*100:7.1f} "
              f"{r['jump_max']*100:9.2f} {r['n_jump']:6d} {r['accel_max']*100:7.2f}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hdf5")
    ap.add_argument("--demos", default="")
    a = ap.parse_args()
    only = [s.strip() for s in a.demos.split(",") if s.strip()] or None
    analyze(a.hdf5, only)
