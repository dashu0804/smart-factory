#!/usr/bin/env python3
"""把多个 LeIsaac 采集的 HDF5 合并成一个（demo_0..demo_N 重新编号），可指定每份数据的"权重"。

用法：
  python merge_hdf5.py out.hdf5 SRC[*WEIGHT] [SRC[*WEIGHT] ...] [--success-only] [--min-frames N]

  SRC*2   表示这份数据**重复两遍**（训练时被抽中的概率翻倍 —— lerobot 的 DataLoader 是
          均匀 shuffle、没有 sample weight 接口，所以"加权"只能靠重复条数实现）。

  --success-only  只搬 success=True 的片段
  --min-frames N  只搬帧数 ≥ N 的片段（默认 1）

只搬运 data/demo_* 这些组（含各自 attrs，如 success），逐组 h5py copy。
"""
import argparse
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
    args = ap.parse_args()

    with h5py.File(args.out, "w") as out:
        grp = out.create_group("data")
        n = 0
        for spec in args.srcs:
            src, weight = parse_src(spec)
            with h5py.File(src, "r") as f:
                keys = sorted(
                    (k for k in f["data"].keys() if k.startswith("demo_")),
                    key=lambda k: int(k.split("_")[1]),
                )
                picked = []
                for k in keys:
                    d = f["data"][k]
                    if args.success_only and not bool(dict(d.attrs).get("success", False)):
                        continue
                    if d["actions"].shape[0] < args.min_frames:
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
