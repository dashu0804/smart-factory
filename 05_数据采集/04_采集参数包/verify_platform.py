#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_platform.py —— 平台体检：确认这套采集参数是否真的生效。

两种跑法：

1) 只做静态检查（任何 python 都行，会被 Isaac Sim 的 Kit 启动器影响时用这个）：
       python3 verify_platform.py --repo ~/leisaac --skip-runtime

2) 连仿真一起查（推荐，需要 Isaac Sim 的 python）：
       cd ~/isaac-sim-6.0.1
       ./python.sh -c "exec(open('/path/to/04_采集参数包/verify_platform.py').read())" --repo ~/leisaac

注意：不要用 `./python.sh verify_platform.py`，Isaac Sim 6.0.1 下会报
      ImportError: cannot import name '_deprioritize_prebundle_paths' from 'isaaclab'

输出：终端 PASS/FAIL 表 + `体检报告_<时间>.json`。
退出码：0 全 PASS；1 有 FAIL；2 参数错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

# python.sh -c "exec(open(...).read())" 时没有 __file__
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
PKG_FILES = HERE / "files"

RESULTS: list[dict] = []


def add(pid: str, name: str, ok: bool, detail: str) -> None:
    RESULTS.append({"id": pid, "check": name, "pass": bool(ok), "detail": detail})
    print(f"{'✅ PASS' if ok else '❌ FAIL'}  {pid:<4} {name}\n         {detail}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- 静态检查
FILES_TO_COMPARE = [
    "source/leisaac/leisaac/devices/device_base.py",
    "source/leisaac/leisaac/devices/action_process.py",
    "source/leisaac/leisaac/devices/keyboard/bi_so101_keyboard.py",
    "source/leisaac/leisaac/devices/keyboard/so101_keyboard.py",
    "source/leisaac/leisaac/devices/keyboard/gripper_latch.py",
    "source/leisaac/leisaac/tasks/smart_factory/smart_factory_env_cfg.py",
    "source/leisaac/leisaac/utils/camera_view.py",
    "scripts/environments/ros2_chassis_teleop.py",
    "scripts/convert/hdf5_to_lerobot_v3.py",
]

REGEX_EXPECT = [
    ("S01", "source/leisaac/leisaac/devices/keyboard/bi_so101_keyboard.py",
     r"self\.pos_sensitivity\s*=\s*0\.01\s*\*\s*sensitivity", "pos_sensitivity = 0.01"),
    ("S02", "source/leisaac/leisaac/devices/keyboard/bi_so101_keyboard.py",
     r"self\.joint_sensitivity\s*=\s*0\.15\s*\*\s*sensitivity", "joint_sensitivity = 0.15"),
    ("S03", "source/leisaac/leisaac/devices/keyboard/bi_so101_keyboard.py",
     r"self\.rot_sensitivity\s*=\s*0\.15\s*\*\s*sensitivity", "rot_sensitivity = 0.15"),
    ("S04", "source/leisaac/leisaac/devices/keyboard/bi_so101_keyboard.py",
     r'LEISAAC_KEY_MAX_HOLD",\s*"90"', "看门狗 90 帧"),
    ("S05", "source/leisaac/leisaac/devices/keyboard/gripper_latch.py",
     r"close_step:\s*float\s*=\s*0\.05", "close_step = 0.05"),
    ("S06", "source/leisaac/leisaac/devices/keyboard/gripper_latch.py",
     r"preload:\s*float\s*=\s*0\.02", "preload = 0.02"),
    ("S07", "source/leisaac/leisaac/devices/keyboard/gripper_latch.py",
     r"contact_ratio:\s*float\s*=\s*0\.65", "contact_ratio = 0.65"),
    ("S08", "source/leisaac/leisaac/devices/keyboard/gripper_latch.py",
     r"settle_steps:\s*int\s*=\s*12", "settle_steps = 12"),
    ("S09", "source/leisaac/leisaac/devices/keyboard/gripper_latch.py",
     r"max_hold_step:\s*float\s*=\s*0\.04", "max_hold_step = 0.04"),
    ("S10", "source/leisaac/leisaac/tasks/smart_factory/smart_factory_env_cfg.py",
     r'LEISAAC_GRASP_FRICTION",\s*"1\.2"', "GRASP_FRICTION 默认 1.2"),
    ("S11", "source/leisaac/leisaac/tasks/smart_factory/smart_factory_env_cfg.py",
     r'LEISAAC_RANDOMIZE_BANANA",\s*"0"', "RANDOMIZE_BANANA 默认关"),
    ("S12", "scripts/environments/ros2_chassis_teleop.py",
     r"camera_panel\.update\(\)", "相机面板每步刷新"),
    ("S13", "scripts/environments/ros2_chassis_teleop.py",
     r"teleop_interface\.reset\(\)", "回合边界清键盘缓冲"),
    ("S14", "scripts/convert/hdf5_to_lerobot_v3.py",
     r"rdcc_nbytes", "h5py 大块缓存"),
    ("S15", "scripts/convert/hdf5_to_lerobot_v3.py",
     r"smooth_actions", "动作平滑参数"),
    ("S16", "scripts/convert/hdf5_to_lerobot_v3.py",
     r"trim_idle", "静默帧裁剪参数"),
    ("S17", "source/leisaac/leisaac/utils/camera_view.py",
     r"downscale", "相机面板降采样"),
    ("S18", "reproduce/collect.env", r"EPISODE_TIME=180", "EPISODE_TIME=180"),
    ("S19", "reproduce/collect.env",
     r'EXTRA_SIM_ARGS="--lock_chassis --enable_cameras --start_x 2\.70 --start_y 0\.95 --start_yaw 3\.1416"',
     "起点 2.70/0.95/π"),
    ("S20", "source/leisaac/leisaac/devices/keyboard/bi_so101_keyboard.py",
     r"pan_sensitivity", "大臂单独灵敏度系数（双臂键盘）"),
    ("S21", "source/leisaac/leisaac/devices/keyboard/so101_keyboard.py",
     r"pan_sensitivity", "大臂单独灵敏度系数（单臂键盘）"),
    ("S22", "reproduce/collect.env",
     r"(?:export\s+)?LEISAAC_PAN_SENSITIVITY=0\.35", "大臂灵敏度 = 0.35"),
]


def static_checks(repo: Path) -> None:
    # 1) 文件级：与参数包内文件逐字节比较
    diff_files, miss_files = [], []
    for rel in FILES_TO_COMPARE:
        src, dst = PKG_FILES / rel, repo / rel
        if not dst.is_file():
            miss_files.append(rel)
        elif src.is_file() and sha256(src) != sha256(dst):
            diff_files.append(rel)
    ok = not diff_files and not miss_files
    add("F00", "9 个结构文件与参数包一致",
        ok,
        "全部一致" if ok else f"缺失 {miss_files}；内容不同 {diff_files}")

    # 2) 数值/锚点
    for pid, rel, pat, label in REGEX_EXPECT:
        p = repo / rel
        if not p.is_file():
            add(pid, label, False, f"文件不存在：{rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        add(pid, label, re.search(pat, text) is not None,
            f"{rel}" + ("" if re.search(pat, text) else f"  ← 未匹配 /{pat}/"))


# ---------------------------------------------------------------- 运行时检查
def runtime_checks(repo: Path) -> None:
    # Isaac Sim 的 omni.* 只有 SimulationApp 启动后才可导入。
    # python.sh -c 起的是裸 Python，必须先 bootstrap 一个 headless app。
    import atexit
    from isaacsim import SimulationApp
    _app = SimulationApp({"headless": True, "enable_cameras": True})
    atexit.register(_app.close)

    sys.path.insert(0, str(repo / "source" / "leisaac"))
    import gymnasium as gym  # noqa: E402
    import torch  # noqa: E402
    import leisaac  # noqa: F401,E402  触发任务注册
    from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
    from leisaac.utils.sim_modes import ensure_observations  # noqa: E402

    TASK = "LeIsaac-SmartFactory-v0"
    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    cfg.use_teleop_device("bi-keyboard")
    ensure_observations(cfg)
    env = gym.make(TASK, cfg=cfg).unwrapped
    env.reset()

    # R01 动作维度 16
    try:
        dim = int(env.action_manager.total_action_dim)
    except Exception:
        dim = -1
    add("R01", "动作维度 = 16（bi-keyboard IK）", dim == 16, f"total_action_dim = {dim}")

    # R02 香蕉初始位置 + 质量
    b = env.scene["banana"]
    pos = b.data.root_pos_w[0].tolist()
    ok_pos = abs(pos[0] - 2.315) < 0.02 and abs(pos[1] - 1.23) < 0.05
    add("R02", "香蕉位置 ≈ (2.315, 1.23)", ok_pos,
        f"实测 ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f})")

    mass = float(b.data.default_mass[0].item()) if hasattr(b.data, "default_mass") else -1.0
    add("R03", "香蕉质量 ≈ 0.12 kg", abs(mass - 0.12) < 0.01, f"mass = {mass}")

    # R04 随机化关闭：连续两次 reset 位置应完全相同
    p1 = b.data.root_pos_w[0].tolist()
    env.reset()
    p2 = b.data.root_pos_w[0].tolist()
    same = max(abs(a - c) for a, c in zip(p1, p2)) < 1e-6
    add("R04", "香蕉位置随机化已关闭（两次 reset 同位置）", same,
        f"p1=({p1[0]:.4f},{p1[1]:.4f}) p2=({p2[0]:.4f},{p2[1]:.4f})")

    # R05 抓取材质摩擦系数 = 1.2（从 USD stage 读）
    try:
        from pxr import Usd, UsdPhysics
        stage = env.sim.stage
        vals = {}
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.MaterialAPI):
                api = UsdPhysics.MaterialAPI(prim)
                s = api.GetStaticFrictionAttr().Get()
                d = api.GetDynamicFrictionAttr().Get()
                vals[prim.GetPath().pathString] = (round(float(s), 3) if s is not None else None,
                                                   round(float(d), 3) if d is not None else None)
        banana_mat = [v for k, v in vals.items() if "Banana" in k]
        ok_f = bool(banana_mat) and all(v == (1.2, 1.2) for v in banana_mat)
        add("R05", "香蕉/夹爪材质摩擦 = 1.2", ok_f, f"Banana 材质 {banana_mat}；全部材质共 {len(vals)} 个")
    except Exception as e:  # pragma: no cover
        add("R05", "香蕉/夹爪材质摩擦 = 1.2", False, f"读取失败：{e}")

    # R06 闭爪锁存默认参数
    try:
        import inspect
        from leisaac.devices.keyboard.gripper_latch import GripperLatch
        sig = inspect.signature(GripperLatch.__init__)
        d = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect._empty}
        want = {"close_step": 0.05, "preload": 0.02, "contact_ratio": 0.65,
                "settle_steps": 12, "max_hold_step": 0.04}
        bad = {k: d.get(k) for k, v in want.items() if abs(float(d.get(k, -1)) - v) > 1e-9}
        add("R06", "GripperLatch 默认参数", not bad, f"不符项 {bad}" if bad else f"全部符合 {want}")
    except Exception as e:
        add("R06", "GripperLatch 默认参数", False, f"导入失败：{e}")

    env.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="LeIsaac 仓库根目录")
    ap.add_argument("--skip-runtime", action="store_true", help="只做静态检查")
    ap.add_argument("--out", default=None, help="报告输出路径")
    args = ap.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    if not (repo / "source" / "leisaac").is_dir():
        print(f"[错误] {repo} 不像 LeIsaac 仓库（缺 source/leisaac）")
        return 2

    print(f"仓库：{repo}\n时间：{time.strftime('%F %T')}\n" + "─" * 72)
    static_checks(repo)
    if not args.skip_runtime:
        print("─" * 72)
        try:
            runtime_checks(repo)
        except Exception as e:
            add("RXX", "运行时检查未能执行", False, f"{type(e).__name__}: {e}")
    print("─" * 72)

    fails = [r for r in RESULTS if not r["pass"]]
    print(f"合计 {len(RESULTS)} 项：PASS {len(RESULTS) - len(fails)} / FAIL {len(fails)}")
    out = Path(args.out) if args.out else HERE / f"体检报告_{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {"repo": str(repo), "time": time.strftime("%F %T"),
               "pass": len(RESULTS) - len(fails), "fail": len(fails), "results": RESULTS}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告：{out}")
    if fails:
        print("\n有 FAIL 项 → 先别采集。看上面每项后面的说明。")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
