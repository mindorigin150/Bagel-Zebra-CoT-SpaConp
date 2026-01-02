## 分析 1：当前 SFT 实际在做什么（CoT / CE loss 行为）

训练主循环中，语言侧损失是通过如下路径计算的：

- `pretrain_unified_navit.py` 中：
  - `loss_dict = fsdp_model(**data)` 调用 `Bagel.forward`；
  - 随后对 `loss_dict["ce"]` 做归一化和加权得到最终 CE loss。
- `modeling/bagel.py` 中 `Bagel.forward`：

  ```python
  if ce_loss_indexes is not None:
      packed_ce_preds = self.language_model.lm_head(last_hidden_state[ce_loss_indexes])
      ce = F.cross_entropy(packed_ce_preds, packed_label_ids, reduction="none")
  ```

这意味着：

- 数据侧会构造一串连续的 `packed_text_ids`，包含整个 prompt + CoT 推理 + 最终答案 token；
- `last_hidden_state` 是针对此整段 packed 序列的隐状态；
- `ce_loss_indexes` 这个布尔 mask 决定 **在哪些位置的 token 上计算 CE loss**。

在当前 CO3D 训练配置下，`ce_loss_indexes` 很大概率覆盖了 CoT 和答案的绝大部分 token，这会带来几个直接后果：

1. **优化器主要在“记住整段话怎么说”，而不是“如何选对动作”**  
   - CoT 文本高度同质（固定 `<think>…I will orbit 30 degrees…</think>` 模板），token 数多，梯度密集；  
   - 反之，真正代表动作/选项的 token 数很少，在总 loss 中的占比被稀释。  
   - 结果：模型更容易学会「在这类输入下复刻一整段特定风格的输出」，而非真正抽取视觉/几何信息去做决策。

2. **单一 CoT 模板在 CE loss 下强行主导了行为分布**  
   - 每个 CoT token 都被当作“必须精准预测”的监督信号；  
   - 当模型遇到类似「多视图 + 问题」的输入时，即便 bench 提示要求「只输出 A/B/C 或短指令」，训练中压倒性的经验仍然是「生成 `<think>…I will …` 这类长段文字」。  
   - 这解释了为什么在其他 bench 上会看到：明明要求输出指令/选项，模型仍然习惯性输出整段思维过程。

3. **能力（3D 推理）和表达风格（固定 CoT 话术）被强绑定**  
   - 当前训练目标把「正确的几何判断」和「特定的话术模板」绑成了一个整体：只有当整段 CoT token 一字不差时 loss 才最低；  
   - 这阻碍了能力向其他输出接口的迁移——例如希望在纯多选题上只输出 `A/B/C`，能力本身难以从话术外壳中分离出来。

总结：  
在现有 SFT 设计下，模型被强烈驱动去模仿「整段 CoT 模式」，而不是专注于「视觉 + 几何 → 动作 token」这一能力本身；这直接导致了其他 bench 上的格式崩坏和模式固化。

---

## 分析 2：为什么微调后 Bagel 生图变成噪音

Bagel 是统一的多模态模型：同一套语言 + 视觉骨干既用于图文理解，也用于图像生成（diffusion 风格的 latent 预测）。在 CO3D 微调过程中，生成分支变成纯噪音，大致是以下因素叠加导致的。

### 2.1 统一骨干在小数据上被理解任务「重写」

- 微调脚本同时打开了 `visual_und`（理解）和 `visual_gen`（生成），并且默认不冻结生成相关参数（如 `llm2vae`, `time_embedder`, 共享 Transformer 层）。  
- CO3D 数据量远小于原始预训练语料，且分布极窄（桌面物体、多视角轨迹等），但学习率和步数足以对共享 backbone 做实质性更新。  
- 理解任务（CoT 推理 + CE loss）在文本部分提供了大量、高强度的梯度，而生成任务（MSE）只在 CO3D 场景的 latent 上施加约束。  
- 结果：  
  - Transformer/MoE 的参数在「更适合 CO3D 推理」的方向上移动；  
  - 原先对通用 text→latent 映射的良好配置被破坏；  
  - diffusion 采样时，连续多步 denoise 都使用了这套「被理解任务重写过」的网络，微小偏差被不断积累，最终导致 latent 落在 VAE 流形之外，decode 成为噪音。

### 2.2 CE 与 MSE 有效权重失衡

- CE 端：
  - 文本序列很长（prompt + CoT + 答案），几乎每个 token 都参与 CE（见分析 1）；  
  - 总体 CE 梯度在语言/共享层上的影响巨大。  
- MSE 端：
  - 仅在有限的 latent token 上计算，且数据分布狭窄（CO3D）；  
  - 与原始生图预训练相比，覆盖的 latent 空间极小。  
- 即使脚本中 `ce_weight` 和 `mse_weight` 数值相同，**实际对共享参数的影响仍然是 CE ≫ MSE**。  
- 这会使生成分支在「非 CO3D 条件文本」区域缺乏约束，原来对广泛 prompt 有效的 text→latent 映射被扭曲甚至遗忘，从而在其他 bench 上采样时直接退化为噪音。

### 2.3 条件分布和格式偏移：CO3D interleaved vs. 原始文生图

- 原始 Bagel 生图训练：
  - 条件文本多为描述图像的 caption、风格 prompt 等广义自然语言；  
  - latent 覆盖多种场景和内容。  
- 当前 CO3D 微调：
  - 文本几乎全是「多视图 + 空间推理 + around CoT」，与一般文生图 prompt 形式差异巨大；  
  - latent 来自单一 CO3D 数据集，覆盖面窄。  
- 在统一 backbone 上，对这批偏分布的 `(text, latent)` 做继续训练，相当于在「CO3D 特定区域」强行重写 text→latent 映射，而对其他文本形式几乎没有约束。  
- 这解释了为何：  
  - 对接近 CO3D 风格的条件，模型可能还能生成某种结构化内容；  
  - 对原来 Bagel 支持良好的文生图 prompt，生成能力却明显崩溃。

### 2.4 MoE / token 路由被理解任务统治

- `Bagel.forward` 中，若启用 MoE，会将文本 token 与视觉理解 token 作为「理解 token」，latent token 作为「生成 token」一起送入同一套专家路由：  

  ```python
  packed_und_token_indexes = packed_text_indexes
  if packed_vit_token_indexes is not None:
      packed_und_token_indexes = torch.cat([packed_text_indexes, packed_vit_token_indexes], dim=0)
  extra_inputs.update(
      packed_und_token_indexes=packed_und_token_indexes,
      packed_gen_token_indexes=packed_vae_token_indexes,
  )
  ```

- 在 CO3D 微调中，理解任务样本和梯度占主导地位：  
  - MoE 的 gating 会优先适配文本 + ViT 理解 token 的分布；  
  - 对生成重要的一些专家被持续弱化或误用；  
  - latent token 的路由模式被重新塑形，不再匹配原始生成预训练时的专家分配。  
- diffusion 采样过程中，如果 latent token 走向「错误专家组合」，每一步预测的 `v_t` 偏差都会叠加累积，最终 decode 成为噪音图。

### 2.5 interleaved 序列排布与采样假设不一致

- CO3D 数据采用图文交错（interleaved）的序列格式：多张视图、文本推理和动作/答案 token 混在同一个 packed 序列中。  
- 如果训练时期望的 token 排布（text + latent + timestep 的相对位置）与推理时 sampling 代码中构造的序列结构不一致（例如训练中习惯 interleaved，多模态混排，而生图采样仍按原始「先 text 后 latent」的模板），则：  
  - 训练学到的 attention / 位置编码模式与 sampling 实际输入不匹配；  
  - diffusion 在「错误的几何/位置信息」下迭代，进一步放大噪声。

---

总体结论：

- 在统一多模态 Bagel 上，使用小规模、分布极偏的 CO3D interleaved 数据做强 SFT，且 CE loss 主导语言/共享层更新，会不可避免地破坏原有 text→latent 生成向量场；  
- 由于 VAE 冻结、diffusion 多步采样对参数极为敏感，这种破坏会在采样过程中被放大，表现为「在其他 bench 的生图几乎完全退化为噪音」。  
- 要既增强 3D 理解又保住生图能力，需要在损失设计、参数冻结/解冻范围、任务混合和序列排布上做更细致的控制，而不能把生成和理解完全当作同权、同分布的任务一起粗暴微调。

