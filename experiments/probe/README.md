# Probe 运行指南

这份文档说明 `experiments/probe` 这套实验应该如何运行，以及每一步会产出什么结果。

默认约定：

- 当前工作目录是仓库根目录 `/data1/Bagel-Zebra-CoT-SpaConp`
- 默认配置文件是 `experiments/probe/configs/default_probe.yaml`
- 当前默认数据后端是 `co3d_parquet`
- 当前默认模型路径已经写在配置里：`/data2/models/BAGEL-7B-MoT`

报告目录现在采用“每次运行一个独立 run 目录”的方式：

- 根目录仍然是 `experiments/probe/reports`
- 每次执行脚本时，都会在下面新建一个形如
  `20260421T120000_123456Z__cfg-default_probe__variant-image`
  的子目录
- 其中会包含：
  - 时间戳
  - config 文件名
  - 当前 `image_variant`

如果你希望同一轮 pipeline 的多个脚本写入同一个 run 目录，需要在各个命令里复用同一个 `--run-tag`。

## 1. 先检查配置

运行实验之前，先检查配置文件：

- `model.model_path`
- `data.dataset_root`
- `data.backend`
- `extraction.layer_indices`
- `extraction.token_groups`

当前默认配置文件位置：

```bash
experiments/probe/configs/default_probe.yaml
```

当前默认设置表示：

- 从第 `6 / 13 / 20` 层提取中间 `hidden_states`
- 对 `vit` 和 `vae` 两类 token 做 pooling
- 使用 `co3d_parquet`
- 默认处理 `train / val / test` 三个 split

## 1.1 第一层存在性实验

第一层实验现在已经整理成 5 个 protocol，并且分别提供了 `image` 和 `object_only` 两套 config。

5 个 protocol 分别是：

- `v_static`
  - 单张图，只输入 `vit_image`
- `a_static`
  - 单张图，只输入 `vae_image`
- `va_joint`
  - 单张图，同时输入 `vit_image` 和 `vae_image`
- `v_to_a_incremental`
  - 先写入 `vit` block，再写入 `vae` block，并且取最后一步的 `vae` hidden states
- `a_to_v_incremental`
  - 先写入 `vae` block，再写入 `vit` block，并且取最后一步的 `vit` hidden states

这些 config 在：

```bash
experiments/probe/configs/stage1
```

命名规则是：

- `stage1_<protocol>_image.yaml`
- `stage1_<protocol>_object_only.yaml`

例如：

```bash
experiments/probe/configs/stage1/stage1_v_static_image.yaml
experiments/probe/configs/stage1/stage1_a_to_v_incremental_object_only.yaml
```

这些 stage1 config 有几个固定约束：

- 只跑 `test` split
- `prompt=""`
- `timestep=0.0`
- layer 使用 `[1, 3, 5, ..., 25]`
- 每个 protocol 和 `image_variant` 都使用独立的 `cache_dir`

因此第一层实验中，不同 protocol 的 cache 不会写到同一个目录里，并且单个 cache 文件名本身也已经包含：

- `protocol_name`
- `use_vit/use_vae`
- `incremental_order`
- `query_modality`
- `prompt_hash`

也就是说，stage1 这 5 组协议不会互相覆盖 cache。

当前 cache 已经改成分层目录结构，形如：

```bash
experiments/probe/cache/stage1/v_static/image/
  backend-co3d_parquet/
    proto-v_static/
      variant-image/
        test/
          apple/
            360_37862_72577/
              frame000097__sem-static__grp-vit__t-0p0__ctx-1__tag-default__h-....pt
```

也就是说：

- `backend / protocol / image_variant / split / category / sequence` 放在目录层级里
- 文件名只保留 `frame_name`、少量局部字段和稳定 hash

这样既便于人工查看，也可以避免再次出现“单个文件名过长”的报错。

## 2. 数据准备

如果你已经有现成的 `co3d_parquet`，可以直接跳到第 3 步。

### 2.1 构建目录版 co3d 子集

```bash
python experiments/probe/scripts/build_probe_dataset.py \
  --source-root /data1/interleaved-umm/original \
  --output-root experiments/probe/datasets/co3d \
  --per-category 100 \
  --overwrite
```

这一步会生成目录版数据布局：

```bash
experiments/probe/datasets/co3d
```

### 2.2 导出成 parquet

```bash
python experiments/probe/scripts/export_probe_to_parquet.py \
  --dataset-root experiments/probe/datasets/co3d \
  --output-root experiments/probe/datasets/co3d_parquet \
  --overwrite
```

这一步会生成 parquet 数据布局：

```bash
experiments/probe/datasets/co3d_parquet
```

## 3. 先做一个小规模 smoke test

如果你只是想先确认流程能否跑通，不要一开始就跑完整个 `train / val / test`。

建议先只提取 `test`：

```bash
python experiments/probe/scripts/extract_states.py \
  --config experiments/probe/configs/default_probe.yaml \
  --mode static \
  --run-tag my_probe_run \
  --split test
```

这里进度条里如果显示：

```bash
extract-static:test
```

意思就是：当前正在对 `test` split 做 single-view static feature extraction。

## 4. 正式运行顺序

### 4.0 第一层实验的推荐运行方式

如果你现在就是要跑第一层实验，优先使用下面这个 bash 脚本：

```bash
bash experiments/probe/scripts/run_stage1_matrix.sh image
```

这条命令会按顺序执行 5 个 `image` protocol：

- `v_static`
- `a_static`
- `va_joint`
- `v_to_a_incremental`
- `a_to_v_incremental`

如果你要跑 `object_only`，执行：

```bash
bash experiments/probe/scripts/run_stage1_matrix.sh object_only
```

如果你要两套都跑，执行：

```bash
bash experiments/probe/scripts/run_stage1_matrix.sh both
```

这个脚本会依次调用：

- `launch_extract_states.py`
- `run_existence.py`

并且会自动使用 config 文件名作为 `run_tag`。

默认值是：

- `PYTHON_BIN=/root/miniconda3/envs/bagel_new/bin/python`
- `GPUS=0,1,2,3,4,5,6,7`

如果你要覆盖它们，可以直接在命令前面传环境变量，例如：

```bash
PYTHON_BIN=/root/miniconda3/envs/bagel_new/bin/python \
GPUS=0,1,2,3 \
bash experiments/probe/scripts/run_stage1_matrix.sh image
```

注意：

- 前 3 个 protocol 会使用 `--mode static`
- 后 2 个 protocol 会使用 `--mode incremental`
- 当前 `small / medium / large` bucket 仍然沿用代码中的 `<=55 / <=105 / >105`

### 4.0.1 第一层 cross retrieval 实验

如果你已经运行过上面的第一层实验，可以直接使用已有 cache 计算跨 token family 的 retrieval：

```bash
bash experiments/probe/scripts/run_stage1_cross_retrieval_matrix.sh image
```

这条命令会执行 4 个 `image` 实验：

- `static_vit_to_vae`
  - query 使用 `stage1_v_static_image.yaml` 的 `vit` feature
  - gallery 使用 `stage1_a_static_image.yaml` 的 `vae` feature
- `static_vae_to_vit`
  - query 使用 `stage1_a_static_image.yaml` 的 `vae` feature
  - gallery 使用 `stage1_v_static_image.yaml` 的 `vit` feature
- `joint_vit_to_vae`
  - query 和 gallery 都使用 `stage1_va_joint_image.yaml`
  - query token group 是 `vit`，gallery token group 是 `vae`
- `joint_vae_to_vit`
  - query 和 gallery 都使用 `stage1_va_joint_image.yaml`
  - query token group 是 `vae`，gallery token group 是 `vit`

如果你要运行 `object_only`，执行：

```bash
bash experiments/probe/scripts/run_stage1_cross_retrieval_matrix.sh object_only
```

如果你要两套都运行，执行：

```bash
bash experiments/probe/scripts/run_stage1_cross_retrieval_matrix.sh both
```

这一步不会重新提取 feature，只会读取已有的 pooled feature cache。输出会写入：

```bash
experiments/probe/reports/stage1_cross_<name>_<variant>/cross_retrieval/<name>__test.json
```

这里的 retrieval 会按 `frame_id` 排除 query 和 gallery 中的同一张图，因此 `vit retrieve vae` 不会只因为同一 frame 的跨 token similarity 高而得到虚高结果。

### 4.1 提取 static features

这一步是后续大部分实验的前置步骤。

```bash
python experiments/probe/scripts/extract_states.py \
  --config experiments/probe/configs/default_probe.yaml \
  --mode static \
  --run-tag my_probe_run
```

这一步会逐张图执行：

- one-shot packed probe forward
- 提取指定层的中间 `hidden_states`
- 对 `vit` / `vae` token 做 pooling
- 将结果缓存到磁盘

如果你有多张 GPU，并且想把 extraction 按数据分片并行执行，优先使用下面这个 launcher：

```bash
python experiments/probe/scripts/launch_extract_states.py \
  --config experiments/probe/configs/default_probe.yaml \
  --mode static \
  --split test \
  --run-tag my_probe_run \
  --gpus 0,1,2,3,4,5,6,7
```

这条命令会：

- 每张卡启动一个独立 worker
- 每个 worker 只处理自己的 frame 子集
- 结果仍然写入同一个 `cache/features`
- 每个 worker 的日志写到 `experiments/probe/reports/extraction/launch_extract_states.rankXX.log`

如果你要跑完整个 `train / val / test`，可以去掉 `--split test`。

### 4.2 运行 existence probe

```bash
python experiments/probe/scripts/run_existence.py \
  --config experiments/probe/configs/default_probe.yaml \
  --run-tag my_probe_run
```

这一步会基于缓存好的 pooled feature 计算：

- cross-view retrieval
- pair AUC
- positive-negative gap
- 按视角差 bucket 的指标

### 4.3 运行 linear probe

```bash
python experiments/probe/scripts/run_linear_probe.py \
  --config experiments/probe/configs/default_probe.yaml \
  --run-tag my_probe_run
```

这一步会训练两个诊断性 probe：

- same-instance / different-instance probe
- pose probe

### 4.4 训练 decoupler

```bash
python experiments/probe/scripts/train_decoupler.py \
  --config experiments/probe/configs/default_probe.yaml \
  --run-tag my_probe_run
```

这一步会在 frozen pooled features 上训练 decoupling head。

### 4.5 运行 incremental experiment

```bash
python experiments/probe/scripts/run_incremental.py \
  --config experiments/probe/configs/default_probe.yaml \
  --run-tag my_probe_run
```

这一步会测试：

- context size 从 1 增加到 4 时，内部表征怎样变化
- 不同 `incremental_order` 的影响

### 4.6 汇总报告

```bash
python experiments/probe/scripts/render_report.py \
  --config experiments/probe/configs/default_probe.yaml \
  --run-tag my_probe_run
```

这一步会把各个 JSON 结果汇总成一个总的 `summary.json`。

## 5. 可选步骤：joint extraction

如果你还想单独缓存 joint-context feature，可以运行：

```bash
python experiments/probe/scripts/extract_states.py \
  --config experiments/probe/configs/default_probe.yaml \
  --mode joint \
  --split test \
  --run-tag my_probe_run \
  --context-size 4
```

注意：

- 这一步不是主线必需步骤
- 当前 `existence`、`linear_probe`、`decoupling` 默认使用的是 `static` cache

## 6. 结果保存在哪里

### 6.1 feature cache

feature cache 会实时写入：

```bash
experiments/probe/cache/features
```

这里的每个 `.pt` 文件对应一张 frame 或一个 joint sequence 的缓存结果。

这一层是**边运行边写**，所以即使 extraction 还没有完全结束，你也已经可以在这个目录下看到结果文件。

### 6.2 extraction manifest

当 extraction 任务完整结束后，才会统一写 manifest：

```bash
experiments/probe/reports/<run_tag>/extraction/static_manifest.json
experiments/probe/reports/<run_tag>/extraction/joint_manifest_<split>.json
```

如果你中途中断 extraction，通常会出现：

- `cache/features` 里已经有很多 `.pt`
- `reports/extraction/*.json` 还没有生成

这属于正常现象。

### 6.3 各阶段报告

后续各阶段的结果位置如下：

- existence：

```bash
experiments/probe/reports/<run_tag>/existence/test__<image_variant>.json
```

- linear probe：

```bash
experiments/probe/reports/<run_tag>/linear_probe/train_to_test.json
```

- decoupling：

```bash
experiments/probe/reports/<run_tag>/decoupling/train_to_test.json
experiments/probe/reports/<run_tag>/decoupling/decoupler.pt
```

- incremental：

```bash
experiments/probe/reports/<run_tag>/incremental/test.json
```

- 汇总报告：

```bash
experiments/probe/reports/<run_tag>/summary.json
```

## 7. 常用运行方式

### 7.1 只跑 test split 的 static extraction

```bash
python experiments/probe/scripts/extract_states.py \
  --config experiments/probe/configs/default_probe.yaml \
  --mode static \
  --split test
```

### 7.2 重新覆盖已有 cache

```bash
python experiments/probe/scripts/extract_states.py \
  --config experiments/probe/configs/default_probe.yaml \
  --mode static \
  --split test \
  --overwrite
```

### 7.3 用 8 卡并行执行 static extraction

```bash
python experiments/probe/scripts/launch_extract_states.py \
  --config experiments/probe/configs/default_probe.yaml \
  --mode static \
  --gpus 0,1,2,3,4,5,6,7
```

### 7.4 用 8 卡并行执行 test split 的 static extraction

```bash
python experiments/probe/scripts/launch_extract_states.py \
  --config experiments/probe/configs/default_probe.yaml \
  --mode static \
  --split test \
  --gpus 0,1,2,3,4,5,6,7
```

### 7.5 用已有 cache 直接计算 existence

```bash
python experiments/probe/scripts/run_existence.py \
  --config experiments/probe/configs/default_probe.yaml \
  --split test
```

## 8. 遇到问题时先检查什么

### 8.1 脚本导入失败

如果之前看到过：

```bash
ModuleNotFoundError: No module named 'experiments'
```

现在这些 CLI 脚本已经补过 `sys.path` 处理。请确认你是从仓库根目录运行命令。

### 8.2 数据后端问题

如果使用 `co3d_parquet`，运行环境里需要有 `pyarrow`。

### 8.3 feature 已经存在但 reports 还没出现

这是正常现象。因为：

- feature cache 是实时写入
- extraction manifest 是任务完成后统一写入

### 8.4 想先验证流程，不想跑太久

优先只跑：

```bash
--split test
```

不要一开始就跑完整个 `train / val / test`。

### 8.5 绘图脚本缺少 matplotlib

如果运行 `plot_existence.py` 时看到类似：

```bash
ModuleNotFoundError: No module named 'matplotlib'
```

说明当前环境里还没有安装 `matplotlib`。请切换到已有绘图库的实验环境，或者先在当前环境中安装它。

## 9. 推荐的最短主线

如果你现在只想先把主线跑通，建议按这个顺序：

```bash
python experiments/probe/scripts/extract_states.py --config experiments/probe/configs/default_probe.yaml --mode static --split test
python experiments/probe/scripts/run_existence.py --config experiments/probe/configs/default_probe.yaml --split test
python experiments/probe/scripts/run_linear_probe.py --config experiments/probe/configs/default_probe.yaml --train-split train --eval-split test
python experiments/probe/scripts/train_decoupler.py --config experiments/probe/configs/default_probe.yaml --train-split train --eval-split test
python experiments/probe/scripts/run_incremental.py --config experiments/probe/configs/default_probe.yaml --split test
python experiments/probe/scripts/render_report.py --config experiments/probe/configs/default_probe.yaml
```

如果你先只想确认 extraction 能跑通，就先执行第一条命令即可。

## 10. 绘图

目前 `existence` 的结果可以通过独立脚本生成论文风格的 figure。脚本会读取一个 `image` run，以及一个可选的 `object_only` run，并且输出：

- 每个 metric 一张主图
- 一张 `image` 与 `object_only` 的背景影响总结图
- `plot_manifest.json`
- `best_layers.json`

默认输出目录在：

```bash
experiments/probe/reports/plots/<plot_run_tag>
```

### 10.1 只绘制单个 image run

```bash
python experiments/probe/scripts/plot_existence.py \
  --report-root-image experiments/probe/reports/<image_run_tag> \
  --split test
```

### 10.2 同时比较 image 和 object_only

```bash
python experiments/probe/scripts/plot_existence.py \
  --report-root-image experiments/probe/reports/<image_run_tag> \
  --report-root-object-only experiments/probe/reports/<object_only_run_tag> \
  --split test
```

### 10.3 只画指定 metric

```bash
python experiments/probe/scripts/plot_existence.py \
  --report-root-image experiments/probe/reports/<image_run_tag> \
  --report-root-object-only experiments/probe/reports/<object_only_run_tag> \
  --split test \
  --metrics recall_at_1 pair_auc positive_negative_gap
```

脚本会自动完成这些比较：

- 不同 layer 的比较
- `small / medium / large` view gap 的比较
- `vit / vae` token 的比较
- `image / object_only` 的背景影响比较

每张图中都会包含：

- baseline 虚线
- 最优点高亮
- 清晰的图例和标题
- 同时导出的 `pdf` 和 `png`
