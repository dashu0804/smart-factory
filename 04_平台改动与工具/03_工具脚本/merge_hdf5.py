#!/usr/bin/env python3
"""把多个 LeIsaac 采集的 HDF5 合并成一个（demo_0..demo_N 重新编号），可指定每份数据的"权重"。

用法：
  python merge_hdf5.py out.hdf5 SRC[*WEIGHT] [SRC[*WEIGHT] ...] [--success-only] [--min-frames N]

  SRC*2   表示这份数据**重复两遍**（训练时被抽中的概率翻倍 —— lerobot 的 DataLoader 是
          均匀 shuffle、没有 sample weight 接口，所以"加权"只能靠重复条数实现）。

  --success-only  只搬 success=True 的片段
  --min-frames N  只搬帧数 ≥ N 的片段（默认 1）
  --min-nonzero-frac F  只搬"非全零动作"的片段：要求非零帧占比 ≥ F（默认 0 = 不启用）。
                  用于剔除"定时采集把空跑片段误标为 success"的废条（这类条动作全 0，学不到东西）。

只搬运 data/demo_* 这些组（含各自 attrs，如 success），逐组 h5py copy。
"""
import argparse
import pathlib
import sys

import h5py


def parse_src(spec: str) -> tuple[str, int]:
    if "*" in spec:
        path, w = spec.rsplit("*", 1)
        return path, max(1, int(w))
    return spec, 1


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("out")
    ap.add_argument("srcs", nargs="+", help="路径，可写成 path*2 表示重复两遍")
    ap.add_argument("--success-only", action="store_true")
    ap.add_argument("--min-frames", type=int, default=1)
    ap.add_argument("--min-nonzero-frac", type=float, default=0.0)
    ap.add_argument("--exclude", default="", help="逗号分隔的 \"文件名前缀:demo_x\" 组合，用于剔除个别片段，例如 10_3:demo_14")
    args = ap.parse_args()

    excl = []  # [(stem 后缀 or "", demo 名)]
    for e in args.exclude.split(","):
        e = e.strip()
        if not e:
            continue
        s, _, d = e.rpartition(":")
        excl.append((s, d))

    with h5py.File(args.out, "w") as out:
        grp = out.create_group("data")
        n = 0
        for spec in args.srcs:
            src, weight = parse_src(spec)
            stem = pathlib.Path(src).stem  # 例如 sf_pick_banana_11_12_10_3
            with h5py.File(src, "r") as f:
                keys = sorted(
                    (k for k in f["data"].keys() if k.startswith("demo_")),
                    key=lambda k: int(k.split("_")[1]),
                )
                picked = []
                for k in keys:
                    d = f["data"][k]
                    if any(d == k and (s == "" or stem.endswith(s)) for s, d in excl):
                        print(f"[merge]   按 --exclude 跳过 {stem}:{k}", flush=True)
                        continue
                    if args.success_only and not bool(dict(d.attrs).get("success", False)):
                        continue
                    if d["actions"].shape[0] < args.min_frames:
                        continue
                    if args.min_nonzero_frac > 0.0:
                        import numpy as np
                        a = d["actions"][:]
                        frac = float((np.abs(a).max(axis=1) > 1e-4).mean())
                        if frac < args.min_nonzero_frac:
                            print(f"[merge]   跳过 {k}（{d['actions'].shape[0]} 帧，非零动作占比 {frac:.2f} < {args.min_nonzero_frac}）", flush=True)
                            continue
                    picked.append(k)
                for rep in range(weight):
                    for k in picked:
                        f.copy(f["data"][k], grp, name=f"demo_{n}")
                        n += 1
            print(f"[merge] {src}（权重 {weight}）→ 选中 {len(picked)} 条 → 累计 {n} 条", flush=True)

    with h5py.File(args.out, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        frames = sum(int(f["data"][k]["actions"].shape[0]) for k in keys)
        print(f"[merge] 完成：{len(keys)} 条 demo / {frames} 帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
