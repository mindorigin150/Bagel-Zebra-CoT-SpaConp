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

## How to modify pos_reg_weight for experiments

The config file `configs/experiments/v9/v9.2-objaverse-64views-bagel.yaml` contains:
```yaml
loss:
  gen_smoothap:
    pos_reg_weight: 0.2   # <-- change this value
```
Edit this single line to set the desired `pos_reg_weight`. The layer ablation configs (v9.2-...-8/16/24.yaml) inherit from this file, so they automatically pick up the change.

## Experiment Plan

### Phase 1: Find optimal pos_reg_weight (iterative exploration)

**Goal**: Find the `pos_reg_weight` value that produces the best training dynamics.

**Method**: You decide which values to try. Run up to **8 rounds** of exploration. Each round:
1. Pick a `pos_reg_weight` value to test
2. Edit the value in `v9.2-objaverse-64views-bagel.yaml`
3. Run training for up to **100 steps** (can stop early at ~50 steps if results are clearly bad)
4. Analyze the metrics, then decide the next value to try

**Evaluation criteria for a GOOD `pos_reg_weight`** (all must hold):
- `gen_smoothap/ap_loss` is **continuously decreasing** — this is the primary loss, it must keep improving
- `gen_smoothap/gap` (= pos_sim - neg_sim) is **continuously increasing** — the model is learning to discriminate
- `gen_smoothap/neg_sim` is **continuously decreasing** — negative pairs are being pushed apart
- `gen_smoothap/pos_sim` stays **close to 1** (e.g., > 0.8) — positive pairs remain well-matched
- `gen_smoothap/pos_reg` is **small relative to ap_loss** — the regularization is auxiliary, NOT dominant

**Signs of a BAD `pos_reg_weight`**:
- **Too large**: `pos_reg` dominates the loss, `ap_loss` stagnates or barely decreases, `gap` stays flat because the model spends all capacity keeping `pos_sim` high instead of learning ranking
- **Too small** (or 0): `pos_sim` collapses toward 0, both `pos_sim` and `neg_sim` drop to near-zero, features become uninformative even if `ap_loss` decreases
- **Early stopping signal**: If by step 50, `ap_loss` is flat AND `pos_reg > ap_loss`, kill early — this weight is too large

**After exploration**: Record the best value and update `v9.2-objaverse-64views-bagel.yaml` with it.

### Phase 2: Layer ablation (100 steps each)

Compare which LLM layer produces the best features for 3D correspondence. Use the optimal `pos_reg_weight` from Phase 1.

Run 4 experiments **sequentially**, each for **100 steps** then kill.

| # | Config | Feature source |
|---|--------|---------------|
| 1 | `v9.2-objaverse-64views-bagel.yaml` | Last layer (default) |
| 2 | `v9.2-objaverse-64views-bagel-8.yaml` | Layer 8 |
| 3 | `v9.2-objaverse-64views-bagel-16.yaml` | Layer 16 |
| 4 | `v9.2-objaverse-64views-bagel-24.yaml` | Layer 24 |

**Evaluation criteria**: Same as Phase 1. The best layer should have the largest `gap`, lowest `ap_loss`, and stable `pos_sim`.

### Phase 3: Full training run (3000 steps)

After Phase 1 and Phase 2 complete:
1. Ensure `v9.2-objaverse-64views-bagel.yaml` has the optimal `pos_reg_weight` from Phase 1
2. Run it (last layer features, optimal pos_reg_weight) for the full **3000 steps**
3. No need to kill — let it run to completion
4. Follow the same GPU occupation protocol during loading

## Per-Experiment Procedure

For each short experiment:
1. Ensure `occupy.py` is running in the `occupy` session
   (`tmux send-keys -t occupy "..." Enter`)
2. Start training in the `train` session
   (`tmux send-keys -t train "python launch.py configs/experiments/v9/$CONFIG" Enter`)
3. Poll the `train` session with `tmux capture-pane -t train -p -S -200` and wait for loss to start printing (~10 min loading)
4. Once loss appears: stop `occupy.py` (`tmux send-keys -t occupy C-c`), then start `occupy_adaptive.py` in the `occupy` session
5. Monitor metrics via `tmux capture-pane -t train -p -S -200`; wait until target step or early-stop condition
6. Stop `occupy_adaptive.py` (`tmux send-keys -t occupy C-c`), immediately start `occupy.py` in the `occupy` session, then kill training (`tmux send-keys -t train C-c`)
7. Save the training log to `logs/` directory (e.g. `tmux capture-pane -t train -p -S - > logs/<name>.log`)

## Log Recording

Save all experiment logs to `logs/`. Use descriptive filenames, e.g.:
```
logs/
  # Phase 1: pos_reg_weight exploration
  phase1-reg0.1-100steps.log
  phase1-reg0.05-50steps-early-stop.log
  ...

  # Phase 2: layer ablation
  phase2-last-layer-100steps.log
  phase2-layer8-100steps.log
  phase2-layer16-100steps.log
  phase2-layer24-100steps.log

  # Phase 3: full run
  phase3-full-3000steps.log
```

At the end of each Phase, write a summary to `logs/summary.md` recording:
- Which values/configs were tested and their key metrics
- Which was selected as best and why
- Any decisions made for subsequent phases