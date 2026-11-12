#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
apply_params.py —— 按 参数清单.json 把采集参数应用到一个 LeIsaac 平台仓库。

用法（在解压后的参数包目录里执行）：
    python3 apply_params.py --repo ~/leisaac                # 全量应用（先备份）
    python3 apply_params.py --repo ~/leisaac --check        # 只检查，不改文件
    python3 apply_params.py --repo ~/leisaac --only-values  # 只改数值（P05~P16），不动结构文件
    python3 apply_params.py --repo ~/leisaac --no-backup    # 不备份（不推荐）

设计要点：
  * 每一条都幂等：跑第二次应全部报 ALREADY。
  * regex 型补丁只在"锚点存在"时替换，替换后立刻回读确认；匹配失败不静默跳过，记为 FAIL 并在报告里给出原文片段。
  * kv 型只改 reproduce/collect.env 里对应键，不动其它键。
  * 任何一步都不删除文件；备份是整目录 copy（只含将被改动的文件）。
退出码：0 = 全部 OK/ALREADY；1 = 有 FAIL；2 = 参数/路径错误。
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_FILES = HERE / "files"
SPEC = HERE / "参数清单.json"

FILE_TYPES = {"file", "create"}


def load_spec() -> dict:
    if not SPEC.is_file():
        sys.exit(f"[错误] 找不到参数清单：{SPEC}")
    with SPEC.open("r", encoding="utf-8") as f:
        return json.load(f)


def backup(repo: Path, rel_paths: list[str]) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = repo / "params_backup" / f"{stamp}_before_apply_params"
    dest.mkdir(parents=True, exist_ok=True)
    for rel in rel_paths:
        src = repo / rel
        if src.is_file():
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
    with (dest / "APPLIED_FROM.txt").open("w", encoding="utf-8") as f:
        f.write(f"参数包：{HERE}\n时间：{stamp}\n")
        for rel in rel_paths:
            f.write(f"  {rel}\n")
    return dest


def apply_file(repo: Path, param: dict, dry: bool) -> tuple[str, str]:
    rel = param["file"]
    src = PKG_FILES / rel
    dst = repo / rel
    if not src.is_file():
        return "FAIL", f"参数包内缺少文件 {rel}"
    if not dst.parent.is_dir():
        return "FAIL", f"目标目录不存在：{dst.parent}（仓库路径不对？）"
    existed = dst.is_file()
    if existed and src.read_bytes() == dst.read_bytes():
        return "ALREADY", "内容已一致"
    if dry:
        return "WOULD", ("将覆盖" if existed else "将新建") + f" {rel}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "OK", f"{'覆盖' if existed else '新建'} {rel}"


def apply_regex(repo: Path, param: dict, dry: bool) -> tuple[str, str]:
    rel, pat, rep = param["file"], param["pattern"], param["replace"]
    path = repo / rel
    if not path.is_file():
        return "FAIL", f"文件不存在：{rel}"
    text = path.read_text(encoding="utf-8")
    new_text, n = re.subn(pat, rep, text)
    if n == 0:
        # 幂等成功的情况：目标值已经存在但写法不同（比如已被前一次运行改成 replace 的内容）
        if re.search(re.escape(rep.strip()), text):
            return "ALREADY", "目标写法已存在"
        return "FAIL", f"锚点未匹配（pattern: {pat}）"
    if new_text == text:
        return "ALREADY", "已是目标值"
    if dry:
        return "WOULD", f"替换 {n} 处：{rel}"
    path.write_text(new_text, encoding="utf-8")
    # 回读确认
    if rep not in path.read_text(encoding="utf-8"):
        return "FAIL", "写入后回读未找到目标串（可能被格式化）"
    return "OK", f"替换 {n} 处：{rel}"


def apply_kv(repo: Path, param: dict, dry: bool) -> tuple[str, str]:
    rel = param["file"]
    path = repo / rel
    if not path.is_file():
        return "FAIL", f"文件不存在：{rel}"
    lines = path.read_text(encoding="utf-8").splitlines()
    changed, missing = [], []
    for key, val in param["values"].items():
        want = f"{key}={val}"
        hit = False
        for i, line in enumerate(lines):
            if line.strip().startswith("#"):
                continue
            m = re.match(rf"^(\s*(?:export\s+)?{re.escape(key)}=)(.*)$", line)
            if not m:
                continue
            hit = True
            prefix, rest = m.group(1), m.group(2)
            comment = ""
            if "#" in rest:
                idx = rest.index("#")
                comment = "   " + rest[idx:].rstrip()
            new_line = f"{prefix}{val}{comment}"
            if line != new_line:
                lines[i] = new_line
                changed.append(key)
            break
        if not hit:
            missing.append(key)
            lines.append(want)
    if not changed and not missing:
        return "ALREADY", "键值已全部一致"
    if dry:
        return "WOULD", f"改 {changed}；新增 {missing}"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "OK", f"改 {changed}；新增 {missing}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="LeIsaac 仓库根目录")
    ap.add_argument("--check", action="store_true", help="只检查，不写文件")
    ap.add_argument("--only-values", action="store_true", help="只应用 regex/kv（不动结构文件）")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--report", default=None, help="报告输出路径（默认 应用报告_<时间>.md）")
    args = ap.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    if not (repo / "source" / "leisaac").is_dir():
        print(f"[错误] {repo} 不像 LeIsaac 仓库（缺 source/leisaac）。请用 --repo 指到仓库根目录。")
        return 2

    spec = load_spec()
    params = spec["params"]
    if args.only_values:
        params = [p for p in params if p["type"] in ("regex", "kv")]

    print(f"仓库：{repo}")
    print(f"基准：{spec['meta']['baseline_platform']}")
    print(f"模式：{'检查' if args.check else '应用'}{'（仅数值）' if args.only_values else '（全量）'}")
    print("-" * 72)

    if not args.check and not args.no_backup:
        need = sorted({p["file"] for p in params if p["type"] in FILE_TYPES | {"regex", "kv"}})
        bdir = backup(repo, need)
        print(f"已备份 {len(need)} 个文件 → {bdir}\n")

    results = []
    for p in params:
        t = p["type"]
        if t in FILE_TYPES:
            status, msg = apply_file(repo, p, args.check)
        elif t == "regex":
            status, msg = apply_regex(repo, p, args.check)
        elif t == "kv":
            status, msg = apply_kv(repo, p, args.check)
        else:
            status, msg = "SKIP", f"未知类型 {t}"
        results.append((p["id"], p["title"], status, msg))
        flag = {"OK": "✅", "ALREADY": "＝", "WOULD": "…", "FAIL": "❌", "SKIP": "−"}.get(status, "?")
        print(f"{flag} {p['id']} {p['title']} → {status}: {msg}")

    print("-" * 72)
    fails = [r for r in results if r[2] == "FAIL"]
    print(f"合计 {len(results)} 项：OK {sum(1 for r in results if r[2] == 'OK')} / "
          f"ALREADY {sum(1 for r in results if r[2] == 'ALREADY')} / "
          f"WOULD {sum(1 for r in results if r[2] == 'WOULD')} / FAIL {len(fails)}")

    out = Path(args.report) if args.report else HERE / f"应用报告_{time.strftime('%Y%m%d_%H%M%S')}.md"
    with out.open("w", encoding="utf-8") as f:
        f.write(f"# 参数应用报告\n\n- 仓库：`{repo}`\n- 时间：{time.strftime('%F %T')}\n"
                f"- 模式：{'check' if args.check else 'apply'}{' / only-values' if args.only_values else ''}\n\n")
        f.write("| 编号 | 项目 | 结果 | 说明 |\n|---|---|---|---|\n")
        for pid, title, status, msg in results:
            f.write(f"| {pid} | {title} | {status} | {msg} |\n")
        if fails:
            f.write("\n## 需要人工处理\n\n")
            for pid, title, _, msg in fails:
                f.write(f"- **{pid} {title}**：{msg}\n")
    print(f"报告：{out}")

    if fails:
        print("\n有 FAIL 项，请按报告人工处理；不要在此状态下开始采集。")
        return 1
    print("\n全部完成。下一步：跑 verify_platform.py 做体检。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
