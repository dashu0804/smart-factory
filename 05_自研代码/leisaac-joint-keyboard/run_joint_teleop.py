"""启动器：应用补丁后运行**原版**仿真脚本（原文件不动）。

用法（由 ros2_chassis_teleop_joint.sh 调用；也可直接用 Isaac Sim 的 python 跑）::

    ~/isaac-sim-6.0.1/python.sh custom_joint/run_joint_teleop.py \
        --task LeIsaac-SmartFactory-v0 --teleop_device bi-joint-keyboard \
        --start_at shelf --enable_cameras

时序说明
--------
IsaacLab 的很多东西必须在 Kit App 起来之后才能 import（Isaac Sim 的 Python 环境限制）。
所以补丁挂在 `AppLauncher.__init__` 之后执行 —— 那时 App 已就绪，而任务配置/动作配置
还没来得及被 import，正好是打补丁的窗口。
"""

from __future__ import annotations

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SIM = os.path.join(REPO, "scripts", "environments", "ros2_chassis_teleop.py")

if HERE not in sys.path:
    sys.path.insert(0, HERE)

import joint_patch  # noqa: E402  （轻量模块，只做 import）

import isaaclab.app as _isaaclab_app  # noqa: E402

_orig_app_launcher_init = _isaaclab_app.AppLauncher.__init__


def _init_with_patch(self, *args, **kwargs):
    """先正常创建 Kit App，再打补丁（此时 App 已就绪、任务配置尚未 import）。"""
    _orig_app_launcher_init(self, *args, **kwargs)
    joint_patch.apply()


_isaaclab_app.AppLauncher.__init__ = _init_with_patch

if not os.path.isfile(SIM):
    raise SystemExit(f"[joint-launcher] 找不到仿真脚本: {SIM}")

print(f"[joint-launcher] 即将运行 {SIM}（设备名请用 --teleop_device bi-joint-keyboard）")
sys.argv = [SIM] + sys.argv[1:]
runpy.run_path(SIM, run_name="__main__")
