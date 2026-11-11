"""验证"香蕉随机摆位"：连续 reset 6 次，打印每次的香蕉位置 / 离右臂基座距离 / 离收纳盒距离。

用法：
  cd ~/leisaac && ~/isaac-sim-6.0.1/python.sh -c "exec(open('/home/y7000/test_random_layout.py').read())"
"""

import argparse
import math

from isaaclab.app import AppLauncher

_p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(_p)
_a = _p.parse_args([])
_a.enable_cameras = True  # 场景里有 TiledCameraCfg，不开会崩在 Py_Graph
_a.headless = True
app = AppLauncher(_a).app

import gymnasium as gym  # noqa: E402

import leisaac  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.chassis import ChassisController  # noqa: E402

TASK = "LeIsaac-SmartFactory-v0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
env = gym.make(TASK, cfg=cfg).unwrapped
env.reset()
chassis = ChassisController(env)
chassis.apply_pose()


def settle(n=20):
    for _ in range(n):
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)


print("\n=== 连续 6 次 reset（每次都应换位置）===")
seen = []
for i in range(6):
    if i:
        env.reset()
        chassis.apply_pose()
    settle(20)
    b = env.scene["banana"].data.root_pos_w[0].tolist()
    r = env.scene["right_arm"].data.root_pos_w[0].tolist()
    c = env.scene["crate"].data.root_pos_w[0].tolist()
    e = env.scene["eggplant"].data.root_pos_w[0].tolist()
    d_arm = math.hypot(b[0] - r[0], b[1] - r[1])
    d_crate = math.hypot(b[0] - c[0], b[1] - c[1])
    seen.append((round(b[0], 3), round(b[1], 3)))
    print(
        f"#{i + 1} 香蕉 x={b[0]:.3f} y={b[1]:.3f} z={b[2]:.3f} | "
        f"离右臂 {d_arm:.3f} m | 离收纳盒 {d_crate:.3f} m | "
        f"茄子 y={e[1]:.3f} 盒 y={c[1]:.3f}"
    )

print(f"\n6 次不同的位置数：{len(set(seen))} / 6")

# 可达性自检
bad = [s for s in seen if math.hypot(s[0] - 2.633, s[1] - 1.139) > 0.365]
print("超出可达圈(>0.365 m)的摆位：", bad if bad else "无 ✅")

# 关掉随机后应该回到固定位
import os  # noqa: E402

os.environ["LEISAAC_RANDOMIZE_BANANA"] = "0"
import importlib  # noqa: E402

import leisaac.tasks.smart_factory.smart_factory_env_cfg as _m  # noqa: E402

importlib.reload(_m)
_m.RANDOMIZE_BANANA = False
env.reset()
chassis.apply_pose()
settle(20)
b = env.scene["banana"].data.root_pos_w[0].tolist()
print(f"\n关闭随机后：香蕉 x={b[0]:.3f} y={b[1]:.3f}（默认位 2.285 / 1.226）")
print("RESULT OK")
