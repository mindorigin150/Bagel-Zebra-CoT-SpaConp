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

配置文件 `configs/experiments/v9/v9.4-objaverse-64views-bagel.yaml` 中包含以下可调超参：
```yaml
loss:
  gen_smoothap:
    pos_margin: 0.75           # margin-based 正则的激活阈值
    pos_reg_weight: 1.0        # 正则权重
    infonce_temp: 0.1          # InfoNCE 温度（独立于 SmoothAP 温度）
    infonce_alpha: 1.0         # InfoNCE 自适应权重（1.0 = 与 ap_loss 等贡献）
```

**各超参说明：**

| 超参 | 作用 | 机制 |
|------|------|------|
| `pos_margin` | 正则激活阈值 | `pos_reg = relu(pos_margin - pos_sim).mean()`；pos_sim > pos_margin 时梯度为 0，不干预；pos_sim < pos_margin 时产生惩罚推回 |
| `pos_reg_weight` | 正则权重 | 因为 margin-based 在高 pos_sim 时不激活，可以用较大 weight |
| `infonce_temp` | InfoNCE 温度 | 控制 softmax 的尖锐度；越小梯度越尖锐（关注最难负样本），越大越平滑（均匀推开所有负样本） |
| `infonce_alpha` | InfoNCE 自适应权重 | 自动对齐到 ap_loss 尺度：`effective_weight = alpha * ap_loss / infonce_loss`。1.0 = 等贡献，2.0 = infonce 贡献是 ap_loss 的 2 倍 |

编辑此文件中对应的值即可。**严禁修改其他代码文件。**

## Experiment Plan: Iterative Hyperparameter Tuning (v9.4)

**总目标**：找到一组超参组合，使模型在 3D correspondence 任务上产生最佳训练动态。

**配置文件**：`configs/experiments/v9/v9.4-objaverse-64views-bagel.yaml`

**方法**：最多 **15 轮**迭代探索，每轮最多 **150 步**。你根据每轮的训练日志自行决定下一轮的超参调整策略。可在任意轮次判断已达到满意效果后**提前终止**整个实验。

### 每轮流程

1. 根据上一轮的日志分析，决定本轮要调整哪些超参及其新值
2. 编辑 `v9.4-objaverse-64views-bagel.yaml` 中的对应超参
3. 启动训练，运行最多 **150 步**（可提前终止：明显效果差时可在 50-80 步左右 kill）
4. 收集并分析训练日志中的指标，记录本轮结论
5. 决定下一步：继续调参 / 提前结束实验

### 可调超参及建议范围

| 超参 | 当前默认值 | 建议探索范围 | 说明 |
|------|-----------|-------------|------|
| `pos_margin` | 0.75 | 0.5 ~ 0.85 | 过低→正则几乎不激活；过高→始终惩罚，阻碍学习 |
| `pos_reg_weight` | 1.0 | 0.5 ~ 5.0 | 配合 margin-based 机制，可承受较大值 |
| `infonce_temp` | 0.1 | 0.05 ~ 0.5 | 过小→梯度尖锐易震荡；过大→梯度太弱 bootstrap 慢 |
| `infonce_alpha` | 1.0 | 0.3 ~ 3.0 | 自适应权重，1.0 = 与 ap_loss 等贡献；自动对齐尺度，无需关心 loss 绝对值 |

注意：每轮建议只调 1-2 个超参，保持其他不变，方便归因。

### 评估指标与判断标准

监控以下指标（均在训练日志中打印）：

| 指标 | 良好表现 | 异常信号 |
|------|---------|---------|
| `gen_smoothap/ap_loss` | 持续下降 | 停滞不动或上升 |
| `gen_smoothap/gap` (= pos_sim - neg_sim) | 持续增大 | 持平或缩小 |
| `gen_smoothap/hardest_gap` (= pos_sim - hardest_neg_sim) | 从负值逐步增长 | 持续变负（hardest neg 比 pos 更像） |
| `gen_smoothap/neg_sim` | 持续下降 | 不降甚至上升 |
| `gen_smoothap/pos_sim` | 保持较高（> 0.6） | 崩塌至 < 0.5 |
| `gen_smoothap/pos_reg` | 相对于 ap_loss 较小 | 远大于 ap_loss → 正则主导 |
| `gen_smoothap/infonce_loss` | 缓慢下降 | 不下降（temp 太大）或剧烈震荡 |

**好的超参组合的综合特征**：
- `ap_loss` 稳步下降，是 total loss 的主要组成
- `gap` 持续增大，说明模型学会了区分正负样本
- `infonce_loss` 持续下降，说明正样本分类能力在提升
- `pos_reg` 仅在 pos_sim 异常低时介入，正常训练时接近 0
- `pos_sim` 保持在 0.6 以上

**常见异常模式及对策**：
- **pos_sim 崩塌（< 0.5）**：`infonce_alpha` 太大或 `pos_reg_weight` 太小 → 降低 infonce_alpha 或提高 pos_reg_weight
- **ap_loss 停滞 + pos_reg 很大**：`pos_reg_weight` 过大或 `pos_margin` 过高 → 降低 weight 或降低 margin
- **gap 不增长**：`infonce_alpha` 太小，bootstrap 力度不足 → 提高 infonce_alpha
- **infonce_loss 不动**：`infonce_temp` 太大，softmax 太平滑 → 降低 temp
- **训练震荡**：`infonce_temp` 太小，梯度太尖锐 → 提高 temp

### 提前终止条件

满足以下任一条件时可提前结束整个实验：
- 已找到一组超参组合，在 145 步内表现出上述「良好表现」的全部特征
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
6. 持续监控指标，直到达到目标步数（最多 145 步）或触发提前终止条件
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