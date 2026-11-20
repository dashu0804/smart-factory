"""把评测/串联录下的三路相机 PNG 帧拼成视频（front + left_wrist + right_wrist 横排）。"""
import argparse, glob, os, sys
import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True, help="ep 目录，如 /home/y7000/eval_rec/ep1")
p.add_argument("--out", required=True, help="输出文件前缀（不含扩展名）")
p.add_argument("--fps", type=int, default=30)
p.add_argument("--gif_fps", type=int, default=15)
p.add_argument("--scale", type=float, default=1.0)
a = p.parse_args()

cams = ["front", "right_wrist", "left_wrist"]
files = {c: sorted(glob.glob(os.path.join(a.dir, f"{c}_*.png"))) for c in cams}
files = {c: v for c, v in files.items() if v}          # 只保留有帧的相机（单/双路录像也能合成）
n = min(len(v) for v in files.values()) if files else 0
if n == 0:
    sys.exit("没找到帧")
print(f"[video] {a.dir}: 每路 {n} 帧 (front={len(files['front'])})")

# 三路全拼：front 在最左（全局视角），随后 left_wrist / right_wrist
# 顺序可按需调整，但三路都要有，缺哪路就跳过哪路（不静默丢成两路）
ORDER = [c for c in ("front", "left_wrist", "right_wrist") if files.get(c)]
if len(ORDER) < 3:
    print(f"[video] ⚠ 只找到 {len(ORDER)} 路：{ORDER}")
panels = []
for i in range(n):
    row = [np.asarray(Image.open(files[c][i]).convert("RGB")) for c in ORDER]
    panels.append(np.hstack(row))
print(f"[video] 合成 {len(panels)} 帧，尺寸 {panels[0].shape}")

# mp4
import cv2
h, w = panels[0].shape[:2]
if a.scale != 1.0:
    w, h = int(w * a.scale), int(h * a.scale)
    panels = [cv2.resize(p_, (w, h), interpolation=cv2.INTER_AREA) for p_ in panels]
# 必须写 H.264/yuv420p：cv2 的 "mp4v"(MPEG-4 Part2) 在 Windows 播放器/浏览器/微信里打不开
import av as _av

_vc = _av.open(a.out + ".mp4", mode="w", format="mp4")
_vs = _vc.add_stream("libx264", rate=int(a.fps))
_vs.width, _vs.height = w, h
_vs.pix_fmt = "yuv420p"
_vs.options = {"crf": "23", "preset": "medium", "movflags": "+faststart"}
for p_ in panels:
    _f = _av.VideoFrame.from_ndarray(np.ascontiguousarray(p_), format="rgb24")
    _f = _f.reformat(format="yuv420p")
    for _pk in _vs.encode(_f):
        _vc.mux(_pk)
for _pk in _vs.encode():
    _vc.mux(_pk)
_vc.close()
print(f"[video] mp4 → {a.out}.mp4 ({os.path.getsize(a.out + '.mp4') / 1e6:.1f} MB, H.264/yuv420p)")

# gif（降采样+降帧率，方便直接预览）
step = max(1, round(a.fps / a.gif_fps))
gf = [Image.fromarray(p_).resize((w // 2, h // 2), Image.LANCZOS) for p_ in panels[::step]]
gf = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in gf]
gf[0].save(a.out + ".gif", save_all=True, append_images=gf[1:], duration=int(1000 / a.gif_fps), loop=0, optimize=True)
print(f"[video] gif → {a.out}.gif ({os.path.getsize(a.out + '.gif') / 1e6:.1f} MB, {len(gf)} 帧)")
