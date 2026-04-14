# v9-replay15-objaverse-64views-bagel

## 目的

从 **v9 baseline** fork 出来（不带 v9.2+ 的 SmoothAP / InfoNCE），单独混入 15% Bagel replay 数据，**隔离 replay 这一变量**，验证它是否能缓解 pure-objaverse finetune 导致的 Bagel 原 T2I / VLM / Editing 能力灾难性遗忘。

与 v9 baseline 对比可以直接归因到 replay 上。

## 数据配比（生成 : 理解 = 4 : 1）

| 数据组 | 数据源 | weight | 类型 |
|---|---|---|---|
| objaverse_cond_gen | objaverse_100k | 0.85 | 主任务 |
| unified_edit | SEED-Data-Edit-Part2-3 (real + multi_turn) | 0.06 | 生成 (replay) |
| t2i_pretrain | text-to-image-2M (10 shard + Flux-dev 10K) | 0.06 | 生成 (replay) |
| vlm_sft | LLaVA-OneVision-Data (subset) | 0.03 | 理解 (replay) |

## 与 v9 base 的差异

| 字段 | v9 默认 | v9-replay15 override |
|---|---|---|
| `data.dataset_config_file` | `v9-objaverse-64views.yaml` | `v9-objaverse-64views-replay15.yaml` |
| `training.visual_und` | `false` | **`true`**（VLM replay 必需，否则 vlm_sft 加载会出错） |
| `training.ema` | `0.9999` (base 默认) | **`0.999`**（10× 更快响应，避免 mixed-objective 下 EMA 滞后） |
| `training.checkpoint_dir` | `checkpoints_v9-...` | `checkpoints_v9-replay15-...` |
| `training.wandb_name` | `bagel_v9-...` | `bagel_v9-replay15-...` |

其它（lr / lr_scheduler / total_steps / lora / warmup / freeze_vit / loss / num_gpus...）全部继承 v9，无改动。

## 运行前准备（一次性）

### 1. 解压 SEED-Data-Edit 图片（已完成）

```bash
cd datasets/SEED-Data-Edit-Part2-3/real_editing/images && tar xzf images.tar.gz
cd ../../multi_turn_editing/images && cat multi_turn.tar.gz.part-* > multi_turn.tar.gz && tar xzf multi_turn.tar.gz
```

### 2. 三个 replay 数据源转 Bagel 兼容格式

```bash
cd /scratch/by2593/Bagel-Zebra-CoT-SpaConp

# T2I: webdataset tar → parquet  (输入 ~107GB → 输出 ~110GB)
python tools/build_t2i2m_parquet.py \
  --in-dirs datasets/text-to-image-2M/data_512_2M \
            datasets/text-to-image-2M/data_1024_10K \
  --out-dir datasets/replay_processed/text_to_image_2m

# Editing: JSONL + images → parquet  (输入 ~80GB → 输出 ~80GB)
python tools/build_seed_edit_parquet.py \
  --real-ann datasets/SEED-Data-Edit-Part2-3/real_editing/annotations \
  --real-root datasets/SEED-Data-Edit-Part2-3/real_editing/images \
  --mt-ann   datasets/SEED-Data-Edit-Part2-3/multi_turn_editing/annotations \
  --mt-root  datasets/SEED-Data-Edit-Part2-3/multi_turn_editing/images \
  --out-dir  datasets/replay_processed/seed_edit

# VLM: HF parquet → JSONL + images folder  (输入 ~282GB → 输出 ~30GB, 100K cap)
# 默认行为：自动用全部 ~28 个 subset + reservoir random sampling，无需手动指定
python tools/build_llava_ov_jsonl.py \
  --root datasets/LLaVA-OneVision-Data \
  --out-dir datasets/replay_processed/llava_ov_si \
  --max-samples 100000
# 想限定特定 subset：再加 --subsets "sharegpt4v(llava)" "chartqa(...)" ...
```

### 3. 转换完成后释放磁盘（重要 —— 当前剩余 <500GB）

每跑完一个转换就立刻删原始数据，最大化释放空间：

```bash
# T2I 转完后
rm -rf datasets/text-to-image-2M/data_512_2M datasets/text-to-image-2M/data_1024_10K   # -107GB

# SEED 转完后
rm -rf datasets/SEED-Data-Edit-Part2-3/real_editing/images
rm -rf datasets/SEED-Data-Edit-Part2-3/multi_turn_editing/images   # -80GB
# 压缩包 .tar.gz / .part-* 也可一并删（如果还在）

# LLaVA-OV 转完后（最大释放）
rm -rf datasets/LLaVA-OneVision-Data   # -282GB
```

合计可释放 ~470GB。

## Smoke test（正式训练前验证）

```bash
cp data/configs/v9-objaverse-64views-replay15.yaml{,.bak}
sed -i 's/num_used_data: 100000/num_used_data: 100/' data/configs/v9-objaverse-64views-replay15.yaml
sed -i 's/- 100000$/- 100/' data/configs/v9-objaverse-64views-replay15.yaml

bash scripts/train_v4.sh v9-replay15-objaverse-64views-bagel   # 跑 1-2 step
# 期望：四个数据组都打 "Preparing Dataset" 日志、loss 能算、无 schema 报错

mv data/configs/v9-objaverse-64views-replay15.yaml.bak data/configs/v9-objaverse-64views-replay15.yaml
```

## 正式训练

```bash
bash scripts/train_v4.sh v9-replay15-objaverse-64views-bagel
```

## 验证指标

1. 首 200 step 采样分布 ≈ 85:6:6:3（wandb）
2. 主任务 MSE 与 v9 baseline 相近（≤5% 偏差），否则 replay 太重
3. 训完做遗忘评估：fixed 20 T2I + 20 VLM + 20 editing prompts，对比原 Bagel / v9 final / v9-replay15 final 三个 ckpt 的退化幅度

## 回滚

完全可逆：
- `data/dataset_info.py` 只追加 3 条新 key，未改老 key
- 老 yaml `v9-objaverse-64views.yaml` 没动
- 老实验 v9 / v9.4 yaml 没动
