## 问题分析：为何 CoT 模式「洗掉」其他 bench 行为

- 当前 CO3D 相关数据（`task1_v3_*_gemini-3-flash`, `task3_v3_*_gemini-3-flash`）在文本侧高度同质：固定的 `<think>…around…orbit 30 degrees…</think>` 模板 + 最终动作/选项。
- 训练脚本 `train/pretrain_unified_navit.py` 中，语言损失通过 `Bagel.forward` 的 `ce` 计算得到，默认情况下 `ce_loss_indexes` 会覆盖大部分甚至全部文本 token，导致 **整段 CoT 每个 token 都被强监督**。
- 这会让优化器优先「记住如何复刻整段话术」而不是「如何基于视觉/几何信息选对动作」，表现为：
  - 在 CO3D 任务上，模型学会用固定长模板回答；
  - 在其他 bench 上，即使 prompt 要求「只输出选项/指令」，模型仍倾向复刻训练中的 CoT 模板，输出长段 `<think>…`。
- 本质上是：**能力（3D 推理）和表达形式（固定 CoT 模板）绑得太死，且 loss 完全由后者主导**，再叠加继续 SFT 的灾难性遗忘，原有的指令服从和多样表达被覆盖。

## 总体目标

- 在有限 CO3D 数据上注入「真实物体三维感知/视角推理」能力；
- 同时尽量保持原有的指令遵循与多样输出接口，使得：
  - 在 CO3D 风格任务上，仍然可以产出自然的 around-style reasoning；
  - 在其他 bench（尤其是只需要选项/指令的任务）上，**能力提升体现在决策质量**，而非被统一成同一种 CoT 话术。

## 主要改动方向（汇总与补充）

1. **混入少量通用指令数据以减缓灾难性遗忘**  
   - 在 CO3D 数据（think_trace）之外，混入约 5%–20% 的通用指令/多任务数据（包括「只输出选项/短指令」的样本）。  
   - 目的：保持/恢复模型「根据指令调整输出形式」的能力，让新学到的 3D 能力可以在不同接口下被调用，而不是仅在单一 CoT 模板中显现。

2. **将 CE 监督重心收缩到 `<answer>`（动作/选项）token 上**  
   - 利用现有的 `ce_loss_indexes`，在构造 batch 时：
     - 对 prompt 和 `<think>` 部分 token，`ce_loss_indexes=False` 或极低权重；
     - 对 `<answer>` 部分（例如最终的 `A/B/C` 或离散动作 token），`ce_loss_indexes=True`。  
   - 这样梯度主要来自「动作/答案」位置，强制模型把视觉 + 几何信息编码进最后决策头，而不是去背诵整段 CoT。

3. **降低 `<think>` 段的损失权重（或不算 loss）**  
   - 若仍希望保留一部分 CoT 作为语言示范，可开启 `ce_loss_reweighting`：  
     - 为 `<think>` 段 token 设置很小的 `ce_loss_weights`（如 0.05）；  
     - 为 `<answer>` token 设置较大的权重（如 1.0–2.0）。  
   - 这相当于「弱训话术，强训动作」，在不引入显式 mode tag 的前提下，减轻 CoT 模板对行为分布的主导。

4. **对 `<think>` 部分增加正则化（dropout / label smoothing）**  
   - 在 tokenizer/数据侧保持现有 `<think>…</think>` 结构，但在损失和建模上：
     - 对 `<think>` token 应用更强的 label smoothing 或随机 mask（等价于降低这些 token 的信息量）；  
     - 语言模型内部可针对 CoT 区域加大 dropout（如果实现成本可接受）。  
   - 目的：让模型把 CoT 当作「粗粒度风格参考」，而不是逐 token 记忆模板。

5. **同一输入分布下混合「有 CoT」和「无 CoT/短答案」样本**  
   - 对相同/相似的 CO3D 问题，构造两种变体：
     - 变体 A：完整 `<think>…</think><answer>…</answer>`；
     - 变体 B：只保留简短答案（例如只输出 `A/B/C` 或简短动作文本）。  
   - 训练时混合两种样本，让模型学到「同一几何结构可以在不同输出接口下表达」，避免把 3D 能力限定在单一话术壳里。

6. **控制微调强度，避免过度重写基座行为**  
   - 在 `train_co3d.sh` 设定中适度减小「破坏力」：
     - 适当减小 `--lr` 或缩短 `--total_steps`，特别是针对已经 instruction-tuned 的基座；  
     - 如只关心增加 3D 能力，可考虑冻结部分 LLM 层（或使用 LoRA 而非全参更新），让新的梯度主要影响高层表示；  
     - 如果后续工程可行，可在 loss 中加入 KL 正则（新模型 vs. 基座）的约束，限制输出分布偏移幅度。  
   - 这些都旨在让「新能力」以增量方式叠加，而不是把原有多样行为覆盖掉。

## 预期实现落点（面向代码改动）

- **数据与打包层（`PackedDataset` / collate）**  
  - 在构建 `packed_text_ids` / `packed_label_ids` 时，显式标注：
    - `<think>` 段的 token 范围；  
    - `<answer>` 段的 token 范围。  
  - 基于上述范围生成：
    - `ce_loss_indexes`：仅在 `<answer>` token 或少量关键 token 上为 True；  
    - 可选的 `ce_loss_weights`：为 `<think>` token 赋小权重，为 `<answer>` token 赋大权重。

- **训练脚本（`train/pretrain_unified_navit.py`）**  
  - 打开 `ce_loss_reweighting`，使得 `ce = ce * ce_loss_weights` 生效；  
  - 根据实验需要适当调整 `ce_weight` 和 `mse_weight` 的比例，防止视觉生成分支掩盖语言侧梯度；  
  - 在 CO3D + 通用指令混合训练时，通过 dataset config 控制各任务的采样比例（保证 5%–20% 指令数据占比）。

- **模型侧（`modeling/bagel.py`）**  
  - 现有 `Bagel.forward` 已支持 `ce_loss_indexes` / `mse_loss_indexes`，不需要大改；  
  - 若后续希望对 `<think>` 区域单独控制正则，可以在语言模型封装层增加一个可选的「CoT 区域 dropout / label smoothing」开关，但这属于增强项，不是第一步必需。

## 生成能力相关的改动方向补充

在统一 Bagel 上增强 CO3D 理解能力的同时尽量避免破坏通用生图能力，建议在现有框架基础上增加以下几项：

1. **降低 CO3D 微调中生成分支对共享骨干的“破坏力”**  
   - 考虑在 CO3D 微调中暂时关闭 `visual_gen`，或冻结生成相关头部（`llm2vae`, `time_embedder`, 与 VAE 接口层），仅更新与视觉理解/语言相关的参数；  
   - 如果必须继续训练生成分支，可在 CO3D 上使用更小的 `mse_weight`，并显式减少对共享 Transformer 层的更新（例如只解冻上游少量层或通过 LoRA 注入增量参数）。

2. **通过混合生图任务维持原始 text→latent 向量场**  
   - 在 CO3D 数据之外，混入少量原始 Bagel 生图任务或通用 text→image 数据，以保持生成分支在广义 prompt 分布上的基本能力；  
   - 训练时为这类「保形」样本分配一定权重，使生成 MSE 在多种条件文本上都能约束 llm2vae 的行为，而不被 CO3D 小数据集单向拉偏。

3. **检查和对齐训练与采样时的 token 排布**  
   - 明确 CO3D interleaved 数据中 text / ViT tokens / latent tokens 的排布策略，确保 diffusion 采样代码构造的序列结构（text + latent + timestep 位置）与训练时一致；  
   - 如有必要，为生成任务单独定义一种「纯生成模式」的打包方式（非 interleaved），与原始 Bagel 预训练设置兼容，以减少序列结构偏移带来的不稳定。

4. **MoE 路由的生成/理解解耦（如后续工程可行）**  
   - 中期方向：在 MoE gating 上对理解 token 与生成 token 施加不同的正则或路由约束，避免 CO3D 理解任务完全主导生成 token 的专家分配；  
   - 短期可行策略：在 CO3D 微调中限制 MoE 结构的更新范围（例如只更新部分专家或 gating 输入层），降低对原始生成专家配置的扰动。

5. **控制微调总强度与区域性**  
   - 结合上文 CoT/CE 的改动，将 CO3D 微调视为对「高层 3D 推理能力」的增量调优，而非全参数重写：  
     - 使用更小的学习率和/或更少的 steps；  
     - 优先通过 LoRA/adapter 在高层插入新的参数，对底层生成/视觉编码层保持尽量稳定。  
   - 这样可以在提升 CO3D 表现的同时，避免对原始生成向量场做大幅度的全局改变。

## 下一步实验建议

- 先在一小部分 CO3D + 少量指令数据上试验：
  1. 只对 `<answer>` token 计算 CE（`ce_loss_indexes` 限制）；  
  2. 适当减小学习率，监控通用指令 bench 上的格式遵循度；  
  3. 比较：  
     - CO3D 任务上的动作准确率提升情况；  
     - 其他 bench 上「只输出选项/短指令」时的格式和准确率。  
- 同时在少量原始 Bagel 生图任务上做 sanity check，观察不同微调策略（冻结生成头 vs. 同步更新等）对通用生图质量的影响；  
- 若结果显示：CO3D 能力提升且指令/生图行为仍然稳定，再逐步叠加生成相关的补充策略（生图任务混合、MoE 路由优化等），寻找「理解增强 × 生图保真」之间的平衡点。
