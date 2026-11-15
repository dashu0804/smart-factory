#!/usr/bin/env bash
# 一条命令完成 3.6：体检 → 转换 → 训练
# 用法：bash tools/prep_3_6.sh [hdf5 路径，默认 datasets/sf_pick_banana_jit_40.hdf5]
set +u
cd "$(dirname "$0")/.." || exit 1
source reproduce/leisaac_env.sh

SRC="${1:-datasets/sf_pick_banana_jit_40.hdf5}"
REPO="sf_banana_3_6"
ROOT="datasets/lerobot"
LOG="logs/convert_3.6.log"

if [ ! -f "$SRC" ]; then
  echo "❌ 找不到 $SRC"
  exit 1
fi
echo "== 1/3 体检 =="
"$LR_PY" - "$SRC" <<'PY'
import h5py, sys, numpy as np
f = h5py.File(sys.argv[1], "r")
ok = 0; frames = 0; rows = []
for k in sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1])):
    g = f["data"][k]
    n = g["actions"].shape[0]
    succ = bool(g.attrs.get("success", False))
    a = g["actions"][:]
    nz = float((np.abs(a).max(axis=1) > 1e-3).mean()) if n else 0.0
    bz = g["states"]["rigid_object"]["banana"]["root_pose"][:, 2]
    peak = float(bz.max()); end = float(bz[-1])
    good = succ and n >= 100 and nz > 0.05
    if good:
        ok += 1; frames += n
    rows.append((k, n, succ, nz, peak, end, good))
print(f"{'demo':>8} {'帧':>5} {'success':>7} {'非零%':>6} {'峰值z':>6} {'末z':>6}  可用")
for r in rows:
    print(f"{r[0]:>8} {r[1]:>5} {str(r[2]):>7} {r[3]*100:>5.0f}% {r[4]:>6.3f} {r[5]:>6.3f}  {'✅' if r[6] else '—'}")
print(f"\n可用 {ok} 条 / {frames} 帧")
PY

echo "== 2/3 转换 =="
"$LR_PY" scripts/convert/hdf5_to_lerobot_v3.py \
  --hdf5 "$SRC" --repo_id "$REPO" --root "$ROOT" \
  --task "把香蕉放进收纳盒" --fps 30 --trim_idle --smooth_actions 21 --verify 2>&1 | tee "$LOG"
grep -q "\[verify\]" "$LOG" || { echo "❌ 转换失败"; exit 1; }

echo "== 3/3 训练 =="
bash tools/train_3_6.sh > logs/train_3.6.log 2>&1
tail -2 logs/train_3.6.log
