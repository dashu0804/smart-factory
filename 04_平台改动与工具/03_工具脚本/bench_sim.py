from isaaclab.app import AppLauncher
import argparse, math, time
p = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(p)
a = p.parse_args([]); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import gymnasium as gym, torch
import leisaac  # noqa
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.utils.chassis import ChassisController
from leisaac.utils.sim_modes import ensure_observations

t0 = time.time()
task = "LeIsaac-SmartFactory-v0"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
ensure_observations(cfg)
env = gym.make(task, cfg=cfg).unwrapped
env.reset(); ch = ChassisController(env); ch.set_pose(2.70, 0.95, math.pi)
print(f"[bench] 构建耗时 {time.time()-t0:.1f} s, action_dim={env.action_manager.total_action_dim}")

act = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
for _ in range(10):  # 预热
    env.step(act)
torch.cuda.synchronize()

n = 100
t0 = time.time()
for _ in range(n):
    env.step(act)
torch.cuda.synchronize()
dt = (time.time() - t0) / n
print(f"[bench] 每步 {dt*1000:.2f} ms  → {1/dt:.1f} 步/秒（含三路相机渲染）")

# 只渲染、不物理
t0 = time.time()
for _ in range(n):
    app.update()
torch.cuda.synchronize()
print(f"[bench] app.update 每次 {(time.time()-t0)/n*1000:.2f} ms")
env.close(); app.close()
