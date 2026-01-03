## 实验记录模板（Bagel-Zebra-CoT-SpaConp）

本文件用于系统记录 CO3D 微调相关实验，帮助区分不同改动（loss、参数冻结、数据混合等）的因果影响。建议每次实验都在下方追加一节，并保持字段简洁、可对比。

---

### 0. 实验基本信息

- `EXP_ID`：`exp_YYYYMMDD_xxx`（例如 `exp_20250103_A1B0C0`）  
- 日期：  
- 代码版本 / commit：  
- 训练脚本：例如 `scripts/train_co3d.sh`（附必要改动说明）  
- 备注：该实验的核心问题 / 假设（1–2 句话）

---

### 1. 配置摘要（按三条轴记录）

**轴 A：监督位置与权重（CoT / CE 设计）**

- `A_mode`（选一）：
  - `A0_full_cot`：整段 CoT 全部参与 CE（baseline）  
  - `A1_answer_only`：仅 `<answer>` token 参与 CE（`ce_loss_indexes` 只覆盖答案）  
  - `A2_answer_plus_weak_think`：A1 基础上，为 `<think>` token 设置很小权重（开启 `ce_loss_reweighting`）  
  - `A3_answer_plus_reg_think`：A2 基础上，对 `<think>` 应用更强 label smoothing / dropout（如已实现）  
- 具体设置（简要写明 `ce_loss_indexes`/`ce_loss_weights` 的构造方式）：

**轴 B：哪些参数在动（冻结 / LoRA / 生成开关）**

- `B_mode`（选一）：
  - `B0_full_finetune`：理解 + 生成全开，全参更新（baseline）  
  - `B1_und_only`：只训视觉理解/语言分支，生成头与相关层冻结或 `visual_gen=False`  
  - `B2_high_layers_only`：只解冻上层（或使用 LoRA），底层/embedding/生成头冻结  
  - `B3_high_layers_small_lr`：在 B2 的基础上进一步减小学习率 / steps  
- 具体设置（说明哪些模块冻结/LoRA、使用的学习率和 total_steps）：

**轴 C：数据与任务混合（CO3D / 指令 / 生图）**

- `C_mode`（选一）：
  - `C0_co3d_only`：仅 CO3D interleaved 数据（当前 think_trace）  
  - `C1_co3d_plus_instr`：CO3D + 少量通用指令数据（注明大致比例，如 9:1）  
  - `C2_co3d_plus_instr_plus_img`：C1 + 少量原 Bagel 文生图任务（注明比例）  
  - `C3_custom_mix`：自定义混合策略（在下方详细说明）  
- 数据配置（引用 YAML 文件 + 简述各组数据权重）：

---

### 2. 训练细节

- GPU / 节点配置：  
- 关键超参：
  - `lr`：  
  - `total_steps`：  
  - `warmup_steps`：  
  - `ce_weight` / `mse_weight`：  
  - batch / packed tokens 相关：`expected_num_tokens`、`max_num_tokens_per_sample` 等（如有特别调整）  
- 冻结 / LoRA 细节（若有）：  
- 是否恢复自某个 checkpoint：  

---

### 3. 评估设置

- CO3D 任务评估脚本 / 配置：  
  - 指标：如动作/选项准确率、loss 等  
- 外部 bench（指令/多选等）评估方式：  
  - 使用的 prompt / 数据集名称：  
  - 特别关注的格式指标：如「严格只输出 A/B/C 的比例」  
- 生图评估：
  - 使用的代表性 prompt 列表（建议固定 3–5 条）：  
  - 采样参数：steps、guidance scale 等  

---

### 4. 实验结果（简要表格/要点）

**4.1 CO3D / 视角推理任务**

- 训练最终 loss（ce / mse）：  
- 简单 eval 指标（如 top-1 正确率）：  
- 与参照实验（写明 EXP_ID）的对比：提升 / 持平 / 下降：

**4.2 外部 bench（指令/多选）行为**

- 格式遵守情况：
  - 只输出选项/指令的比例：  
  - 常见错误模式：例如依旧输出长 CoT、输出 JSON 等  
- 准确率或主要指标（如有）：  
- 相比参照实验的变化：

**4.3 生图质量**

- 对每个代表性 prompt 的简短主观评价（例如「大体正常」「细节模糊」「完全噪音」）：  
- 如方便，可保存生成图像的路径（不需要贴图）：  
  - `results/images/exp_xxx/prompt_1.png` 等  
- 相比参照实验（尤其是未微调的原始 Bagel）的变化：

---

### 5. 关键结论 & 下一步

- 本次实验验证/否定了哪个假设？  
  - 例如：「A1_answer_only 显著改善了外部 bench 的格式问题，证明整段 CoT CE 是主要干扰源」  
  - 例如：「B1_und_only 保住了生图能力，说明之前生成崩主要来自更新生成头」  
- 哪两个实验建议作为对比 baseline？（写明 EXP_ID）  
- 下一步计划做的改动（1–3 条）：

---

> 使用建议：  
> - 尽量保持每次只在 A/B/C 三条轴之一上做小改动，并与最近的 baseline 做对比；  
> - 所有实验统一用这个模板记录，便于后续回顾「哪个改动带来了关键提升」。  

