# 14 数据集与实验结果清单（2026-11-20）

本目录**只收录清单与小型结果文件**，不收录原始数据本体。

## 为什么没有原始文件

`CONTRIBUTING.md` 禁止提交 HDF5 采集包、checkpoint、视频与发布包。因此本地 24.61 GB 的 9 份采集包、
19 GB 的 6 组 checkpoint、全部 mp4 录像均不入库，只以**可校验清单 + 统计结果**的形式共享。

需要原始数据时的获取方式：

1. 数据集：按 `datasets_manifest.csv` 的文件名与 sha256 向本机（或队内网盘）索取，校验一致后再转换。
2. 模型权重：`outputs/train/sf_banana_act_3.7/checkpoints/030000/pretrained_model`（207 MB，`model.safetensors`
   sha256 `ed246639fe64c1853b5facd41cee851421750fa333823553a1035996665ecf17`），香蕉 3.7 比赛版；
   茄子 v6 权重随 U 盘分发，不入库。
3. 录像：`videos/competition_run.mp4`、`videos/nav_grasp_full.mp4` 等由 `tools/make_video.py` 从帧目录现场合成，
   帧目录同样不入库。

## 文件说明

| 文件 | 内容 | 规模 |
|---|---|---|
| `datasets_manifest.csv` | 9 份采集包的体积、sha256、demo 数、帧数、有效示范数、用途备注 | 9 行 |
| `train_curve_banana_3_7.csv` | 香蕉 3.7 训练曲线（每 50 步一点） | 600 行 |
| `eval_banana_3_7.csv` | 香蕉 3.7 两组装机位置各 20 局逐局结果 | 40 行（另含预热 5 行） |
| `campaign30_egg_banana.csv` | 30 回合整链压测逐回合结果（茄子/香蕉/两件都成） | 30 行 |
| `samples/*.png` | 全流程关键帧 4 张（前视相机，320×240） | 4 张 |

## 关键汇总（与 `09_实验记录/13`、`10_技术报告/03` 一致）

- 采集：9 份包合计 **334 条 demo / 79,214 帧 / 164 条有效示范**，24.61 GB。
- 训练：香蕉 3.7-ACT，60 条有效示范（22,313 帧训练样本），30,000 步，batch 16，loss 由 14.995（第 50 步）
  降到 **0.114（30K 步）**，耗时 1 h 58 min。
- 评测：exact 20/20、measured 20/20，合计 **40/40 = 100%**。
- 压测：茄子 24/30 = 80.0%，香蕉 25/30 = 83.3%，**两件都入盒 20/30 = 66.7%**。
- 全流程：单次 7.0 min，导航 11 段残差 0.00~4.00 mm、横移段 0.000°。

## 复现命令

```bash
# 目录：~/leisaac
# 1) 校验采集包（与清单逐项比对）
sha256sum datasets/*.hdf5

# 2) 训练曲线与评测结果的原始出处
grep -oE "step: *[0-9]+K.*loss:[0-9.]+" logs/train_3.7.log | tail -5
grep "离盒心" logs/eval_3.7_exact.log | tail -20

# 3) 压测逐回合（由 runs/c31_*/campaign.json 汇总而来）
python -c "import json,glob;[print(d, json.load(open(d+'/campaign.json'))['both']) for d in sorted(glob.glob('runs/c31_*'))]"
```
