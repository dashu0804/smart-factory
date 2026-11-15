#!/usr/bin/env python3
"""离线 tracking 测试 v4：逐帧喂数据集真观测，看预测动作与 GT 的偏差按段落分布。

用法：~/miniconda3/envs/leisaac-lerobot-sim/bin/python /home/y7000/offline_track_v4.py --episodes 0,5 --stride 10
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import socket

import numpy as np


def to_b64(arr: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def query(host, port, state, imgs):
    payload = {"images": {k: to_b64(v) for k, v in imgs.items()}, "state": list(map(float, state))}
    with socket.create_connection((host, port), timeout=120) as s:
        f = s.makefile("rwb")
        f.write((json.dumps(payload) + "\n").encode())
        f.flush()
        resp = json.loads(f.readline().decode())
    if resp.get("error"):
        raise RuntimeError(resp["error"])
    return np.asarray(resp["actions"], dtype=np.float32)[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="datasets/lerobot/sf_banana_v4")
    ap.add_argument("--episodes", default="0,5")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--port", type=int, default=5556)
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("sf_banana_v4", root=args.dataset, video_backend="pyav")
    ep_idx = np.asarray(ds.hf_dataset["episode_index"])
    print(f"[ds] {len(ds)} 帧, {ds.num_episodes} 集")

    for ep in [int(x) for x in args.episodes.split(",")]:
        rows = np.where(ep_idx == ep)[0]
        rows = rows[:: args.stride]
        errs, preds, gts, steps = [], [], [], []
        for r in rows:
            fr = ds[int(r)]
            state = np.asarray(fr["observation.state"], dtype=np.float32)
            imgs = {
                k: (np.asarray(fr[f"observation.images.{k}"]) * 255).round().astype(np.uint8).transpose(1, 2, 0)
                for k in ("left_wrist", "right_wrist", "front")
            }
            p = query("127.0.0.1", args.port, state, imgs)
            gt = np.asarray(fr["action"], dtype=np.float32)
            errs.append(np.abs(p - gt).mean())
            preds.append(p)
            gts.append(gt)
            steps.append(int(r) - int(rows[0]))
        errs = np.array(errs)
        preds = np.array(preds)
        gts = np.array(gts)
        n = len(errs)
        seg = max(1, n // 4)
        print(f"\n[ep{ep}] {n} 个采样点（stride {args.stride}）")
        for i in range(4):
            s = slice(i * seg, (i + 1) * seg if i < 3 else n)
            print(
                f"  第{i+1}/4 段  平均|err| {errs[s].mean():.5f}  GT|a|max {np.abs(gts[s]).max():.4f}"
                f"  预测|a|max {np.abs(preds[s]).max():.4f}"
            )
        print(f"  整体 平均|err| {errs.mean():.5f}   预测std {preds.std():.5f}   GTstd {gts.std():.5f}")
        print("  逐维平均幅度（右臂 8 维：dx dy dz droll dpitch dyaw dpan dgrip）")
        print("    真值 " + " ".join(f"{v:.4f}" for v in np.abs(gts[:, 8:]).mean(0)))
        print("    预测 " + " ".join(f"{v:.4f}" for v in np.abs(preds[:, 8:]).mean(0)))
        # 找 GT 有明显动作但预测贴地的帧
        big = np.abs(gts).max(1) > 0.05
        if big.any():
            print(
                f"  GT 有明显动作(|a|>0.05) 的 {big.sum()} 帧里："
                f"预测|a|max 中位 {np.median(np.abs(preds[big]).max(1)):.4f}，"
                f"其中预测<0.02 的 {(np.abs(preds[big]).max(1) < 0.02).sum()} 帧"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
