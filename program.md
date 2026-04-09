# Experiment Execution Guide

## Environment Setup

- All commands must run in the `bagel` conda environment: `conda activate bagel`
- Working directory: `$SCRATCH/Bagel-Zebra-CoT-SpaConp`
- **Strictly prohibited**: modifying any code files (except config yamls as instructed below).

## GPU Utilization Rules (CRITICAL)

The cluster will **reclaim the compute node** if GPU utilization stays too low. Follow these rules exactly:

| State | Action |
|-------|--------|
| No training running | Run `occupy.py` to keep GPUs busy |
| Training is loading (~10 min, GPU utilization low) | Keep `occupy.py` running alongside |
| Training started (loss printing) | Stop `occupy.py`, start `occupy_adaptive.py` |
| Stopping training | Stop `occupy_adaptive.py` FIRST, then immediately start `occupy.py`, then stop training |

## tmux Session Layout

Use two **pre-created** tmux sessions to run training and GPU occupation separately:
- `train` — all training commands run here
- `occupy` — all occupy scripts run here

**Do NOT use `tmux attach`** — attaching from inside another tmux session (e.g. the one Claude Code is running in) will fail with a nesting error. Instead, drive the sessions remotely with `send-keys` (to run commands) and `capture-pane` (to read output). This works regardless of whether you are inside a tmux session yourself.

If the sessions do not yet exist, create them once (detached) before starting experiments:
```bash
tmux new-session -d -s train
tmux new-session -d -s occupy
```

### Sending commands to a session

```bash
# Run a command in the "occupy" session
tmux send-keys -t occupy "conda activate bagel && cd \$SCRATCH && python occupy.py" Enter

# Run a command in the "train" session
tmux send-keys -t train "conda activate bagel && cd \$SCRATCH/Bagel-Zebra-CoT-SpaConp && python launch.py configs/experiments/v9/$CONFIG" Enter

# Send Ctrl-C to stop whatever is currently running in a session
tmux send-keys -t occupy C-c
tmux send-keys -t train  C-c
```

Note the escaped `\$SCRATCH` — you want the variable to expand inside the target shell, not in the shell that calls `send-keys`.

### Reading output from a session

```bash
# Dump the currently visible pane content
tmux capture-pane -t train -p

# Dump the last N lines from scrollback (e.g. last 200 lines)
tmux capture-pane -t train -p -S -200

# Dump everything in scrollback
tmux capture-pane -t train -p -S -
```

Use `capture-pane` to poll training progress, check whether loss has started printing, and extract metrics for analysis — all without attaching.

## Reference Commands

```bash
# Force GPU occupation (use when no training is running) — runs in "occupy" session
tmux send-keys -t occupy "conda activate bagel && cd \$SCRATCH && python occupy.py" Enter

# Adaptive occupation (use during active training) — runs in "occupy" session
tmux send-keys -t occupy "conda activate bagel && cd \$SCRATCH && python occupy_adaptive.py" Enter

# Stop whatever is running in "occupy"
tmux send-keys -t occupy C-c

# Launch training — runs in "train" session
tmux send-keys -t train "conda activate bagel && cd \$SCRATCH/Bagel-Zebra-CoT-SpaConp && python launch.py configs/experiments/v9/$CONFIG" Enter

# Kill training
tmux send-keys -t train C-c
```

## How to modify hyperparameters for experiments

配置文件 `configs/experiments/v9/v9.3-objaverse-64views-bagel.yaml` 中包含以下可调超参：
```yaml
loss:
  gen_smoothap:
    pos_margin: 0.75           # margin-based 正则的激活阈值
    pos_reg_weight: 0.5        # 正则权重
    triplet_margin: 0.15       # triplet loss 要求的最小 gap
    triplet_weight: 1.0        # triplet loss 的权重
```

**各超参说明：**

| 超参 | 作用 | 机制 |
|------|------|------|
| `pos_margin` | 正则激活阈值 | `pos_reg = relu(pos_margin - pos_sim).mean()`；pos_sim > pos_margin 时梯度为 0，不干预；pos_sim < pos_margin 时产生惩罚推回 |
| `pos_reg_weight` | 正则权重 | 因为 margin-based 在高 pos_sim 时不激活，可以用较大 weight |
| `triplet_margin` | 最小 gap 要求 | `triplet_loss = relu(triplet_margin + hardest_neg_sim - pos_sim).mean()`；要求 pos_sim 比最难负样本高出至少 triplet_margin |
| `triplet_weight` | triplet loss 权重 | 与 ap_loss 同量级，在 SmoothAP 梯度退化的初始阶段提供恒定梯度 |

编辑此文件中对应的值即可。**严禁修改其他代码文件。**

## Experiment Plan: Iterative Hyperparameter Tuning (v9.3)

**总目标**：找到一组超参组合，使模型在 3D correspondence 任务上产生最佳训练动态。

**配置文件**：`configs/experiments/v9/v9.3-objaverse-64views-bagel.yaml`

**方法**：最多 **15 轮**迭代探索，每轮最多 **150 步**。你根据每轮的训练日志自行决定下一轮的超参调整策略。可在任意轮次判断已达到满意效果后**提前终止**整个实验。

### 每轮流程

1. 根据上一轮的日志分析，决定本轮要调整哪些超参及其新值
2. 编辑 `v9.3-objaverse-64views-bagel.yaml` 中的对应超参
3. 启动训练，运行最多 **150 步**（可提前终止：明显效果差时可在 50-80 步左右 kill）
4. 收集并分析训练日志中的指标，记录本轮结论
5. 决定下一步：继续调参 / 提前结束实验

### 可调超参及建议范围

| 超参 | 当前默认值 | 建议探索范围 | 说明 |
|------|-----------|-------------|------|
| `pos_margin` | 0.75 | 0.5 ~ 0.9 | 过低→正则几乎不激活；过高→始终惩罚，阻碍学习 |
| `pos_reg_weight` | 0.5 | 0.1 ~ 2.0 | 配合 margin-based 机制，可承受较大值 |
| `triplet_margin` | 0.15 | 0.05 ~ 0.3 | 过小→triplet loss 迅速归零无贡献；过大→要求过高导致梯度冲突 |
| `triplet_weight` | 1.0 | 0.1 ~ 5.0 | 与 ap_loss 的相对权重 |

注意：每轮建议只调 1-2 个超参，保持其他不变，方便归因。

### 评估指标与判断标准

监控以下指标（均在训练日志中打印）：

| 指标 | 良好表现 | 异常信号 |
|------|---------|---------|
| `gen_smoothap/ap_loss` | 持续下降 | 停滞不动或上升 |
| `gen_smoothap/gap` (= pos_sim - neg_sim) | 持续增大 | 持平或缩小 |
| `gen_smoothap/neg_sim` | 持续下降 | 不降甚至上升 |
| `gen_smoothap/pos_sim` | 保持较高（> 0.8） | 崩塌至 < 0.5 |
| `gen_smoothap/pos_reg` | 相对于 ap_loss 较小 | 远大于 ap_loss → 正则主导 |
| `gen_smoothap/triplet_loss` | 逐步下降，最终接近 0 | 始终为 0（margin 太小，无学习信号）或始终很大不收敛（margin 太大） |

**好的超参组合的综合特征**：
- `ap_loss` 稳步下降，是 total loss 的主要组成
- `gap` 持续增大，说明模型学会了区分正负样本
- `triplet_loss` 在初始阶段提供辅助梯度，随着 gap 增大逐步降至 0
- `pos_reg` 仅在 pos_sim 异常低时介入，正常训练时接近 0
- `pos_sim` 保持在 0.8 以上

**常见异常模式及对策**：
- **ap_loss 停滞 + pos_reg 很大**：`pos_reg_weight` 过大或 `pos_margin` 过高 → 降低 weight 或降低 margin
- **pos_sim 崩塌**：`pos_margin` 过低导致正则来不及激活 → 提高 pos_margin 或 pos_reg_weight
- **triplet_loss 始终为 0**：`triplet_margin` 太小，gap 已经满足要求 → 若 ap_loss 仍在正常下降则无需调整；若整体不收敛则提高 margin
- **triplet_loss 居高不下**：`triplet_margin` 过大，模型难以满足 → 降低 margin 或降低 triplet_weight
- **gap 不增长**：triplet 和 ap_loss 可能在互相拉扯 → 降低 triplet_weight 让 ap_loss 主导

### 提前终止条件

满足以下任一条件时可提前结束整个实验：
- 已找到一组超参组合，在 150 步内表现出上述「良好表现」的全部特征
- 经过多轮探索后收敛到一个稳定的超参区间，继续微调已无明显改善
- 15 轮全部用完

## Per-Round Procedure

每轮迭代的操作流程：
1. 编辑 `v9.3-objaverse-64views-bagel.yaml` 中的超参
2. 确保 `occupy.py` 在 `occupy` session 中运行
3. 在 `train` session 中启动训练：
   `tmux send-keys -t train "conda activate bagel && cd \$SCRATCH/Bagel-Zebra-CoT-SpaConp && python launch.py configs/experiments/v9/v9.3-objaverse-64views-bagel.yaml" Enter`
4. 用 `tmux capture-pane -t train -p -S -200` 轮询，等待 loss 开始打印（~10 min 加载时间）
5. loss 出现后：停止 `occupy.py`，启动 `occupy_adaptive.py`
6. 持续监控指标，直到达到目标步数（最多 150 步）或触发提前终止条件
7. 停止 `occupy_adaptive.py` → 立即启动 `occupy.py` → 再 kill training
8. 训练日志由 `launch.py` 自动保存到 `logs/` 目录（无需手动 capture）

## Log Recording

训练日志由 `launch.py` 自动保存到 `logs/` 目录（带时间戳）。

每轮结束后，在 `logs/summary.md` 中追加本轮记录，格式：
```markdown
### Round N
- **超参**: pos_margin=X, pos_reg_weight=X, triplet_margin=X, triplet_weight=X
- **步数**: 实际运行步数
- **关键指标** (最终值): ap_loss=X, gap=X, pos_sim=X, neg_sim =X, pos_reg=X, triplet_loss=X
- **观察**: 一句话总结本轮训练动态
- **下一步**: 下一轮计划调整什么 / 或决定终止实验
```

实验全部结束后，在 summary 末尾写一段**最终结论**，记录最佳超参组合及理由。