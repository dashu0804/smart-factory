"""夹爪"闭爪锁存" —— 按一下 `O` 就持续夹紧，按 `U` 才松开。

为什么要这个东西
----------------
键盘遥操的夹爪走的是 `RelativeJointPositionActionCfg`（`action_process.py`），
它的语义是::

    目标角 = **当前**关节角 + 本步动作

所以松手的瞬间（动作 = 0）目标立刻变回当前角，PD 误差恒为 0 →
**夹爪一点夹紧力都没有**，香蕉/茄子只是"搁"在两指之间。

`datasets/sf_pick_banana_10.hdf5` 里能直接看到后果（demo_15）::

    帧 252  香蕉 z 0.639 ↑   夹爪 18.2°   闭爪命令 0
    帧 270  香蕉 z 0.730 ↑   夹爪 38.3°   闭爪命令 0   ← 被香蕉顶开
    帧 324  香蕉 z 0.859 ↑   夹爪 48.1°   闭爪命令 0   ← 已张到 48°，压根没夹住
    帧 342  香蕉 z 0.604 ↓   夹爪 48.3°   闭爪命令 0   ← 掉回架面

24 条 demo 只有 1 条 success，掉的全是这一类：**抬起来靠的是摩擦挂着，不是夹住**。

状态机（每条臂一份）
--------------------
::

    idle ──按 O──▶ closing ──碰到东西──▶ settle ──斜坡走完──▶ holding
                     │                                        │
                     └──────────按 U（任意状态）──────────────┴──▶ idle

    closing   每步下发 `close_step`（默认 0.08 rad）闭合。
              **早刹车**：某一步实际转过的角度 < `contact_ratio` × 下发量（默认 0.65）
              且连续 `contact_need` 次（默认 2）→ 认为撞到物体了，立刻转 settle。
              这一步很关键：早一步刹车，就不会把手指"顶进"香蕉里
              （顶进去 = 穿模 = 物理引擎弹飞 = 香蕉抽搐/挤飞）
    settle    预压从 0 斜坡升到 `preload`，共 `settle_steps` 步（默认 12 步 ≈ 0.4 s），
              避免"啪一下"压上去
    holding   每步下发 `-preload`（默认 0.02 rad）

为什么 holding 能一直有力：因为动作项每步都用**当前角**重算目标，
下发 -0.02 rad 就是持续 0.02 rad 的 PD 误差 →
夹紧力矩 = 刚度 × 0.02。实测该关节等效刚度约 **35.6**（名义 17.8 的两倍，用力矩反算）
→ 约 **0.7 N·m**，一直存在、不随时间衰减。真机 STS3215 约 3 N·m 上限，
仿真 `effort_limit_sim = 10 N·m` —— 0.7 N·m 属于"轻夹"，夹 0.12 kg 的香蕉足够。

夹得越紧越好吗？不是。夹爪是**位置控制**不是力控：力 ≈ 刚度 × 下发增量，
所以 `preload` 就是"力度旋钮"。按太狠会顶进香蕉 → 穿模 → 被弹飞。
默认 0.02 是"刚好不打滑"的量级；还打滑就调到 0.03；还被挤出去就降到 0.01。

如果香蕉被推得往外张，`参考角 - 当前角` 会变大（上限 `max_hold_step`），
夹紧力自动加大顶回去 —— 相当于一个刚度很高的弹簧把手，比"恒力"更抗扰动。

开关（环境变量）
----------------
- `LEISAAC_GRIP_LATCH=0`     整体关掉，回到旧行为（按住 O 才有夹紧力）
- `LEISAAC_GRIP_PRELOAD=`   夹紧力旋钮（rad，默认 0.02）
- `LEISAAC_GRIP_CLOSE_STEP=` 闭合速度（rad/步，默认 0.08；越小越慢、越不容易顶穿）

采集中还可以**按 `-` / `=` 实时调预压**（每下 0.005 rad），不用重启仿真。
"""

from __future__ import annotations

import numpy as np

#: 实测该夹爪关节的等效刚度（名义 17.8 的两倍，用力矩反算得到）—— 只用于打印提示
_EFF_STIFFNESS = 35.6


def _read_joint_angle(asset, joint_idx: int) -> float:
    """读某个关节当前角度（rad）。`data.joint_pos` 在 IsaacLab 3.0 是 warp ProxyArray，
    直接 `[0, idx]` 返回 tensor，`float()` 即可；拿不到就退回 `.torch`。"""
    jp = asset.data.joint_pos
    try:
        return float(jp[0, joint_idx])
    except Exception:  # noqa: BLE001 - 不同版本 ProxyArray / tensor 的差异
        return float(jp.torch[0, joint_idx])


class GripperLatch:
    """按一下 O 持续夹紧、按 U 松开的状态机（每条臂独立）。"""

    def __init__(
        self,
        enabled: bool = True,
        close_step: float = 0.05,      # 闭合阶段每步增量（rad）
        preload: float = 0.02,         # 保持阶段的夹紧预压（rad）→ ≈0.7 N·m
        contact_ratio: float = 0.65,    # 实际转角 < 该比例 × 下发量 ⇒ 判定为"被挡住"
        contact_need: int = 1,         # 连续几次判定才认为接触（早刹车优先）
        contact_skip: int = 3,         # 前几步不判定（起步加速会误判）
        settle_steps: int = 12,        # 预压斜坡步数（30 Hz 下 ≈0.4 s）
        max_close_steps: int = 60,     # closing 兜底步数
        max_hold_step: float = 0.04,   # holding 单步上限（"被顶开时的回推力"）
        verbose: bool = True,
    ):
        self.enabled = enabled
        self.close_step = close_step
        self.preload = preload
        self.contact_ratio = contact_ratio
        self.contact_need = contact_need
        self.contact_skip = contact_skip
        self.settle_steps = settle_steps
        self.max_close_steps = max_close_steps
        self.max_hold_step = max_hold_step
        self.verbose = verbose
        self._st: dict[str, dict] = {}

    # ── 状态 ──────────────────────────────────────────────────────────────────
    def _side(self, side: str) -> dict:
        return self._st.setdefault(side, self._new_state())

    @staticmethod
    def _new_state() -> dict:
        return {"mode": "idle", "last": None, "block": 0, "steps": 0, "ref": None}

    def mode(self, side: str) -> str:
        return self._side(side)["mode"]

    def on_close(self, side: str):
        """按 O：重新开始闭合（没夹好可以再按一次补一下）。"""
        self._side(side).update(self._new_state(), mode="closing")
        if self.verbose and self.enabled:
            print(f"[grip-latch] {side} 臂：开始闭合（松手也会继续夹住）")

    def on_open(self, side: str):
        """按 U：解除锁存，恢复正常张开。"""
        st = self._side(side)
        if st["mode"] != "idle" and self.verbose:
            print(f"[grip-latch] {side} 臂：松开")
        st.update(self._new_state())

    def clear(self):
        for side in list(self._st):
            self._side(side).update(self._new_state())

    def adjust_preload(self, delta: float):
        """实时调夹紧力（`-` / `=` 键）。"""
        self.preload = float(np.clip(self.preload + delta, 0.0, 0.10))
        if self.verbose:
            print(
                f"[grip-latch] 夹紧预压 → {self.preload:.3f} rad"
                f"（≈{_EFF_STIFFNESS * self.preload:.2f} N·m）"
            )

    # ── 每控制步调用一次 ──────────────────────────────────────────────────────
    def step(self, side: str, angle: float) -> float:
        """返回本步要叠加到夹爪维度的增量（rad）。idle/关闭时返回 0。"""
        if not self.enabled:
            return 0.0
        st = self._side(side)
        mode = st["mode"]

        if mode == "idle":
            return 0.0

        # 自愈：夹爪被"掰"到比参考角大很多 ⇒ 中途 env.reset() 写回过初始位姿
        if st["ref"] is not None and angle > st["ref"] + 0.3:
            st.update(self._new_state())
            if self.verbose:
                print(f"[grip-latch] {side} 臂：夹爪被重置/掰开，解除锁存")
            return 0.0

        if mode == "closing":
            st["steps"] += 1
            if st["last"] is not None:
                moved = abs(angle - st["last"])
                blocked = moved < self.contact_ratio * self.close_step
                st["block"] = st["block"] + 1 if blocked else 0
            st["last"] = angle

            hit = st["steps"] > self.contact_skip and st["block"] >= self.contact_need
            if hit or st["steps"] >= self.max_close_steps:
                st.update(mode="settle", steps=0, ref=angle)
                if self.verbose:
                    why = "碰到物体" if hit else "超时"
                    print(
                        f"[grip-latch] {side} 臂：{why}（闭合角 {np.rad2deg(angle):.1f}°），"
                        f"轻夹保持 ≈{_EFF_STIFFNESS * self.preload:.2f} N·m"
                    )
                return 0.0          # 撞上的这一步先不加压，避免瞬间压过头
            return -self.close_step

        if mode == "settle":
            st["steps"] += 1
            k = min(1.0, st["steps"] / max(1, self.settle_steps))
            if k >= 1.0:
                st["mode"] = "holding"
            return -self.preload * k

        # holding
        return float(
            np.clip(st["ref"] - self.preload - angle, -self.max_hold_step, self.max_hold_step)
        )
