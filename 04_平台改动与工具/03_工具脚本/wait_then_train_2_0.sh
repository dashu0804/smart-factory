#!/usr/bin/env bash
# 等转换进程结束 → 校验集数 → 自动启动 2.0 训练
set -uo pipefail
cd "$(dirname "$0")/.."

while pgrep -f "hdf5_to_lerobot[_]v3" >/dev/null; do sleep 20; done

EP=$(~/miniconda3/envs/leisaac-lerobot-sim/bin/python - <<'PY'
import json, pathlib
p = pathlib.Path('datasets/lerobot/sf_banana_2_0/meta/info.json')
print(json.loads(p.read_text()).get('total_episodes', 0) if p.exists() else 0)
PY
)
echo "[watch] 转换结束，数据集集数 = $EP" | tee -a logs/train_2.0.log
if [ "$EP" -lt 55 ]; then
  echo "[watch] 集数异常（<55），不启动训练" | tee -a logs/train_2.0.log
  exit 1
fi
bash tools/start_train_2_0.sh 2>&1 | tee -a logs/train_2.0.log
