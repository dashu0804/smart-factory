"""数据集体检：是否满足（LeRobot / ACT / pi0）训练的基本条件。

用法：
    ~/miniconda3/envs/leisaac-lerobot-sim/bin/python /home/y7000/analyze_dataset.py <hdf5>
"""
import sys

import h5py
import numpy as np

p = sys.argv[1]
MIN_FRAMES = 100          # 太短的片段没有可学的动作序列
F = h5py.File(p, "r")
demos = sorted([k for k in F["data"].keys()], key=lambda s: int(s.split("_")[1]))

print("=" * 96)
print(f"文件: {p}")
print(f"demo 数: {len(demos)}")
if "meta" in F:
    for k in F["meta"].keys():
        print(f"  meta/{k}: {F['meta'][k][()] if hasattr(F['meta'][k], 'shape') else F['meta'][k]}")
print("=" * 96)

rows = []
tot_frames = 0
tot_success_frames = 0
n_success = 0
for d in demos:
    g = F["data"][d]
    n = g["actions"].shape[0]
    succ = bool(g.attrs.get("success", False))
    has_img = all(k in g["obs"] for k in ("front", "left_wrist", "right_wrist"))
    img_ok = has_img and all(g["obs"][k].shape[0] == n for k in ("front", "left_wrist", "right_wrist"))
    # 冻结帧比例（归一化图像差 < 0.5/255 视为没变）
    frozen = float("nan")
    if img_ok and n > 2:
        fr = g["obs"]["front"][:].astype(np.int16)
        diff = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2, 3))
        frozen = float((diff < 0.5).mean())
        del fr, diff
    a = g["actions"][:]
    pa = g["processed_actions"][:]
    nan_a = int(np.isnan(a).sum() + np.isnan(pa).sum())
    zero_frac = float((np.abs(a) < 1e-6).all(axis=1).mean()) if n else float("nan")
    # 香蕉/物体位姿
    b = g["states"]["rigid_object"]["banana"]["root_pose"][:]
    b_disp = float(np.linalg.norm(b[-1, :3] - b[0, :3])) if n > 1 else 0.0
    b_zmax = float(b[:, 2].max()) if n else 0.0
    # 右臂关节行程
    rj = g["states"]["articulation"]["right_arm"]["joint_position"][:]
    rj_span = float(np.rad2deg(rj.max(0) - rj.min(0)).max()) if n > 1 else 0.0
    rows.append(dict(demo=d, n=n, succ=succ, img_ok=img_ok, frozen=frozen, nan=nan_a,
                     zero=zero_frac, bdisp=b_disp, bzmax=b_zmax, rj=rj_span, a=a, pa=pa))
    tot_frames += n
    if succ:
        n_success += 1
        tot_success_frames += n

print(f"{'demo':>8} {'帧数':>6} {'success':>8} {'图像':>5} {'冻结帧%':>8} "
      f"{'零动作%':>8} {'NaN':>4} {'香蕉位移m':>9} {'香蕉z峰':>8} {'右臂行程°':>9}")
for r in rows:
    print(f"{r['demo']:>8} {r['n']:>6} {str(r['succ']):>8} {('OK' if r['img_ok'] else 'MISS'):>5} "
          f"{100*r['frozen']:>7.1f}% {100*r['zero']:>7.1f}% {r['nan']:>4} "
          f"{r['bdisp']:>9.3f} {r['bzmax']:>8.3f} {r['rj']:>9.1f}")

print("=" * 96)
ok = [r for r in rows if r["n"] >= MIN_FRAMES]
succ_ok = [r for r in ok if r["succ"]]
print(f"总帧数            : {tot_frames}  ({tot_frames/30:.1f} s @30Hz)")
print(f"可用片段(>= {MIN_FRAMES} 帧): {len(ok)} / {len(rows)}   帧数合计 {sum(r['n'] for r in ok)} "
      f"({sum(r['n'] for r in ok)/30:.1f} s)")
print(f"成功片段          : {n_success} / {len(rows)}   成功帧合计 {tot_success_frames} "
      f"({tot_success_frames/30:.1f} s)")
print(f"成功且>= {MIN_FRAMES} 帧 : {len(succ_ok)} 条 -> {[r['demo'] for r in succ_ok]}")

# 全局动作统计
A = np.concatenate([r["a"] for r in ok]) if ok else np.zeros((0, 16))
PA = np.concatenate([r["pa"] for r in ok]) if ok else np.zeros((0, 16))
print("-" * 96)
print("动作维度:", A.shape[1], " 可用片段动作统计 (min / max / mean|abs| / 非零占比)")
names = ["L_dx", "L_dy", "L_dz", "L_dr", "L_dp", "L_dyaw", "L_pan", "L_grip",
         "R_dx", "R_dy", "R_dz", "R_dr", "R_dp", "R_dyaw", "R_pan", "R_grip"]
for i, nm in enumerate(names):
    col = A[:, i]
    print(f"  {nm:>7}: {col.min():+.4f} … {col.max():+.4f}  "
          f"mean|a|={np.abs(col).mean():.4f}  非零={100*(np.abs(col) > 1e-6).mean():.1f}%")
print("-" * 96)
print("actions 与 processed_actions 是否相同:", bool(np.allclose(A, PA, atol=1e-6)))
print("=" * 96)
