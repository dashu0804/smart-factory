"""把评测录下的三路相机 PNG 帧拼成视频（front + right_wrist 左右并排）。"""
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
n = min(len(v) for v in files.values())
if n == 0:
    sys.exit("没找到帧")
print(f"[video] {a.dir}: 每路 {n} 帧 (front={len(files['front'])})")

panels = []
for i in range(n):
    row = [np.asarray(Image.open(files[c][i]).convert("RGB")) for c in ("front", "right_wrist")]
    panels.append(np.hstack(row))
print(f"[video] 合成 {len(panels)} 帧，尺寸 {panels[0].shape}")

# mp4
import cv2
h, w = panels[0].shape[:2]
if a.scale != 1.0:
    w, h = int(w * a.scale), int(h * a.scale)
    panels = [cv2.resize(p_, (w, h), interpolation=cv2.INTER_AREA) for p_ in panels]
vw = cv2.VideoWriter(a.out + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
for p_ in panels:
    vw.write(cv2.cvtColor(p_, cv2.COLOR_RGB2BGR))
vw.release()
print(f"[video] mp4 → {a.out}.mp4 ({os.path.getsize(a.out + '.mp4') / 1e6:.1f} MB)")

# gif（降采样+降帧率，方便直接预览）
step = max(1, round(a.fps / a.gif_fps))
gf = [Image.fromarray(p_).resize((w // 2, h // 2), Image.LANCZOS) for p_ in panels[::step]]
gf = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in gf]
gf[0].save(a.out + ".gif", save_all=True, append_images=gf[1:], duration=int(1000 / a.gif_fps), loop=0, optimize=True)
print(f"[video] gif → {a.out}.gif ({os.path.getsize(a.out + '.gif') / 1e6:.1f} MB, {len(gf)} 帧)")
