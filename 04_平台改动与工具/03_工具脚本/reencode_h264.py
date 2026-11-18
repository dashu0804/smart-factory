#!/usr/bin/env python3
"""把 cv2 写出的 mp4v 视频重编码为 H.264(yuv420p + faststart)。

为什么需要：`cv2.VideoWriter_fourcc(*"mp4v")` 是 MPEG-4 Part 2，Windows 自带播放器、
部分浏览器、微信内置播放器都打不开；要 H.264(avc1) 才能在哪儿都能放。

用法：
    python tools/reencode_h264.py videos/nav_grasp_full.mp4            # 原地重生成（先备份 .mp4v.bak）
    python tools/reencode_h264.py videos/nav_grasp_full.mp4 -o out.mp4
"""
import argparse
import os
import shutil
import sys

import av
import imageio_ffmpeg

ap = argparse.ArgumentParser()
ap.add_argument("src", help="输入 mp4（可以是 mp4v）")
ap.add_argument("-o", "--out", default="", help="输出路径，默认覆盖输入（原文件备份为 .mp4v.bak）")
ap.add_argument("--crf", type=int, default=23)
ap.add_argument("--scale", type=float, default=1.0, help="缩放系数，例如 0.75")
a = ap.parse_args()

src = a.src
out = a.out or src
tmp = os.path.splitext(out)[0] + ".h264tmp.mp4"

inp = av.open(src)
stream = inp.streams.video[0]
fps = float(stream.average_rate) if stream.average_rate else 15.0
n_in = stream.frames or 0

container = av.open(tmp, mode="w", format="mp4")
ost = container.add_stream("libx264", rate=round(fps))
ost.width = int(stream.codec_context.width * a.scale) // 2 * 2
ost.height = int(stream.codec_context.height * a.scale) // 2 * 2
ost.pix_fmt = "yuv420p"          # 关键：yuv420p 才是通用可播格式
ost.options = {"crf": str(a.crf), "preset": "medium", "movflags": "+faststart"}

n = 0
resampler = None
for frame in inp.decode(stream):
    if a.scale != 1.0:
        frame = frame.reformat(width=ost.width, height=ost.height, format="yuv420p")
    elif frame.format.name != "yuv420p":
        frame = frame.reformat(format="yuv420p")
    for packet in ost.encode(frame):
        container.mux(packet)
    n += 1

for packet in ost.encode():
    container.mux(packet)
container.close()
inp.close()

if out == src:
    bak = src + ".mp4v.bak"
    if not os.path.exists(bak):
        shutil.copy2(src, bak)
    os.replace(tmp, src)
else:
    os.replace(tmp, out)

print(f"[reencode] {src} → {out}：{n} 帧 {fps:.1f} fps "
      f"{os.path.getsize(out) / 1e6:.2f} MB（H.264/yuv420p）", flush=True)
