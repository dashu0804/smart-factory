#!/usr/bin/env bash
# LeIsaac 更新 1028-01：茄子直径减半，果身长度不变。
# 放到项目根目录执行：bash ./upgrade_1028_01.sh
# 也可指定目录：bash ./upgrade_1028_01.sh /path/to/leisaac
# Python 标准库即可，不创建备份，不需要重新编译或重新安装环境。
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    echo "用法：bash upgrade_1028_01.sh [项目根目录]"
    echo "先关闭采集与仿真程序，再执行本脚本。"
    echo "茄子果身直径 7 cm → 3.5 cm，果身长度保持 20 cm；碰撞体同步调整。"
    exit 0
fi
if [[ $# -gt 1 ]]; then
    echo "[ERROR] 参数过多。用法：bash upgrade_1028_01.sh [项目根目录]" >&2
    exit 2
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] 找不到 python3。" >&2
    exit 2
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$SCRIPT_DIR" "${1:-}" <<'LEISAAC_UPGRADE_PY'
import ast
import hashlib
import os
from pathlib import Path
import stat
import sys
import tempfile

VERSION = "1028-01"
ASSET = "assets/scenes/smart_factory/eggplant.usda"
OLD_ASSET_SHA = "bf5f054cb35ff47d9dcad9ef37e99020d18e7c7411eff4a5b7df9f4a8b8fc2f9"
NEW_ASSET_SHA = "7532e339d38e6649e8887af44c514828a3cf7136847842fcd1de6470da564c2a"
PATCHES = {
    ASSET: [
        ("        double height = 0.13\n", "        double height = 0.165\n"),
        ("        double radius = 0.035\n", "        double radius = 0.0175\n"),
        ("        double radius = 0.007\n", "        double radius = 0.0035\n"),
    ],
    "source/leisaac/leisaac/assets/scenes/smart_factory_layout.py": [
        ("EGGPLANT_LEN = 0.20  # 茄子总长（含梗）\n",
         "EGGPLANT_LEN = 0.20  # 茄子果身总长（不含梗）\n"
         "EGGPLANT_RADIUS = 0.0175  # 果身半径；直径由 7 cm 缩小一半为 3.5 cm\n"),
        ("EGGPLANT_Z = TIER_HIGH_Z + 0.06  # 茄子（横放半径 0.035 → 落到 0.615）\n",
         "EGGPLANT_Z = TIER_HIGH_Z + EGGPLANT_RADIUS + 0.025  # 横放，生成时底部离台面 2.5 cm\n"),
    ],
    "reproduce/export_props_usd.py": [
        ("EGG_R = 0.035  # 果身半径\n"
         "EGG_LEN = 0.13  # 胶囊圆柱段长度（总长 = 0.13 + 2*0.035 = 0.20）\n"
         "EGG_STEM_R = 0.007\n",
         "EGG_R = layout.EGGPLANT_RADIUS  # 果身半径 0.0175 m，直径减半\n"
         "EGG_LEN = layout.EGGPLANT_LEN - 2 * EGG_R  # 圆柱段 0.165 m，果身总长保持 0.20 m\n"
         "EGG_STEM_R = 0.0035  # 梗的直径同步减半，长度不变\n"),
    ],
    "reproduce/verify_smart_factory_props.py": [
        ("    EGGPLANT_XY,\n    EGGPLANT_Z,\n",
         "    EGGPLANT_XY,\n    EGGPLANT_RADIUS,\n    EGGPLANT_Z,\n"),
        ('    "eggplant": dict(spawn=(*EGGPLANT_XY, EGGPLANT_Z), rest=TIER_HIGH_Z + 0.035, tier=TIER_HIGH_Z,\n',
         '    "eggplant": dict(spawn=(*EGGPLANT_XY, EGGPLANT_Z), rest=TIER_HIGH_Z + EGGPLANT_RADIUS, tier=TIER_HIGH_Z,\n'),
    ],
}


def fail(message):
    raise RuntimeError(message)


def is_project(path):
    return all((path / relative).is_file() for relative in PATCHES)


def stage_file(path, data, mode):
    fd, temporary = tempfile.mkstemp(prefix=".eggplant_upgrade_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), mode)
    except BaseException:
        os.unlink(temporary)
        raise
    return temporary


def main():
    script_dir = Path(sys.argv[1]).resolve()
    explicit = sys.argv[2]
    if explicit:
        repo = Path(explicit).expanduser().resolve()
        if not is_project(repo):
            fail("指定目录缺少本次更新所需的 LeIsaac 文件：" + str(repo))
    else:
        repo = next((p for p in (script_dir, Path.cwd().resolve()) if is_project(p)), None)
        if repo is None:
            fail("找不到项目。请把脚本放到项目根目录，或执行 "
                 "bash upgrade_1028_01.sh /path/to/leisaac")

    changes = []
    # Validate every input and transformed Python file before writing anything.
    for relative, operations in PATCHES.items():
        target = repo / relative
        if target.is_symlink() or os.path.commonpath((str(repo), str(target.resolve()))) != str(repo):
            fail("目标是符号链接或位于项目外，未修改任何文件：" + relative)
        original = target.read_bytes()
        if relative == ASSET:
            digest = hashlib.sha256(original).hexdigest()
            if digest not in (OLD_ASSET_SHA, NEW_ASSET_SHA):
                fail("茄子资产版本不匹配，未修改任何文件。请联系技术支持。")
        text = original.decode("utf-8")
        for old, new in operations:
            old_count, new_count = text.count(old), text.count(new)
            if old_count == 1 and new_count == 0:
                text = text.replace(old, new, 1)
            elif old_count == 0 and new_count == 1:
                pass
            else:
                fail("文件版本不匹配，未修改任何文件：" + relative)
        updated = text.encode("utf-8")
        if relative == ASSET and hashlib.sha256(updated).hexdigest() != NEW_ASSET_SHA:
            fail("茄子资产校验失败，未修改任何文件。")
        if target.suffix == ".py":
            ast.parse(text, filename=str(target))
        if updated != original:
            changes.append((target, original, updated, stat.S_IMODE(target.stat().st_mode)))

    if not changes:
        print("[OK] 已安装更新 " + VERSION + "，无需重复更新。")
        return

    pending = []
    committed = []
    try:
        # Stage all writes first so permissions/disk errors precede replacement.
        for target, original, updated, mode in changes:
            pending.append((target, original, updated, mode, stage_file(target, updated, mode)))
        for target, original, _, _, _ in pending:
            if target.is_symlink() or target.read_bytes() != original:
                fail("更新期间文件发生变化，请关闭相关编辑器后重试：" + str(target))
        for target, original, updated, mode, temporary in pending:
            os.replace(temporary, target)
            committed.append((target, original, updated, mode))
    except BaseException:
        # Original contents exist only in memory; no backup files are retained.
        for target, original, updated, mode in reversed(committed):
            if not target.is_symlink() and target.read_bytes() == updated:
                temporary = stage_file(target, original, mode)
                try:
                    os.replace(temporary, target)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
        raise
    finally:
        for _, _, _, _, temporary in pending:
            if os.path.exists(temporary):
                os.unlink(temporary)

    print("[OK] 更新 " + VERSION + " 已完成。")
    for target, _, _, _ in changes:
        print("[OK] 已更新：" + str(target.relative_to(repo)))
    print("茄子果身直径：7 cm → 3.5 cm；果身长度保持 20 cm，碰撞体和果梗同步调整。")
    print("请重新启动仿真或采集程序，继续使用原来的启动命令。无需重新编译或安装环境。")


try:
    main()
except Exception as exc:
    print("[ERROR] " + str(exc), file=sys.stderr)
    sys.exit(1)
LEISAAC_UPGRADE_PY
