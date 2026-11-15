#!/usr/bin/env python3
"""数据体检：逐条打印关键指标，判断能否用于训练。

用法：python qc_check.py <hdf5> [<hdf5> ...]
判据：success=True 且 ≥100 帧 且 非零动作占比 >5%
    香蕉峰值 z ≥0.80 说明真抬起来了；离盒心距离 <0.13 说明进盒
"""
import sys
import h5py
import numpy as np

CRATE = np.array([2.285, 0.85])
BANANA_START = np.array([2.315, 1.23])


def check(path):
    print(f"\n===== {path} =====")
    with h5py.File(path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        print(f"{'demo':>10} {'帧':>5} {'succ':>5} {'非零%':>6} {'峰值z':>6} "
              f"{'末z':>6} {'离盒心':>6} {'起x':>6} {'起y':>6} {'最长恒':>6}  判定")
        ok, frames, starts = 0, 0, []
        for k in keys:
            g = f["data"][k]
            a = g["actions"][:]
            n = a.shape[0]
            succ = bool(g.attrs.get("success", False))
            nz = float((np.abs(a).max(axis=1) > 1e-3).mean()) if n else 0.0
            bp = g["states"]["rigid_object"]["banana"]["root_pose"][:]
            peak = float(bp[:, 2].max())
            end = bp[-1, :2]
            dxy = float(np.linalg.norm(end - CRATE))
            st = bp[0, :2]
            starts.append(st)
            # 卡键检测：非零行连续完全相同的最大长度
            same = (np.abs(np.diff(a, axis=0)).max(axis=1) < 1e-6) & (np.abs(a[1:]).max(axis=1) > 1e-3)
            longest = cur = 0
            for v in same:
                cur = cur + 1 if v else 0
                longest = max(longest, cur)
            good = succ and n >= 100 and nz > 0.05
            if good:
                ok += 1
                frames += n
            print(f"{k:>10} {n:>5} {str(succ)[:5]:>5} {nz*100:>5.0f}% {peak:>6.3f} "
                  f"{bp[-1,2]:>6.3f} {dxy:>6.3f} {st[0]:>6.3f} {st[1]:>6.3f} {longest:>6}  "
                  f"{'✅' if good else '—'}")
        s = np.array(starts)
        print(f"\n可用 {ok} 条 / {frames} 帧")
        if len(s):
            print(f"起点分布：x {s[:,0].min():.3f}~{s[:,0].max():.3f} (σ={s[:,0].std():.4f})  "
                  f"y {s[:,1].min():.3f}~{s[:,1].max():.3f} (σ={s[:,1].std():.4f})  "
                  f"唯一位置 {len(np.unique(np.round(s, 4), axis=0))} 个")
    return ok, frames


if __name__ == "__main__":
    tot_ok = tot_f = 0
    for p in sys.argv[1:]:
        o, fr = check(p)
        tot_ok += o
        tot_f += fr
    if len(sys.argv) > 2:
        print(f"\n===== 合计 {tot_ok} 条 / {tot_f} 帧 =====")
