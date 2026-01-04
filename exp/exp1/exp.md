# 实验目的

探究是否是 CoT 监督过强导致模型只会输出 think 了

尝试以下几种设

具体而言：

- `A_mode`：
  - `A0_full_cot`：整段 CoT 全部参与 CE（baseline）  
  - `A1_answer_only`：仅 `<answer>` token 参与 CE（`ce_loss_indexes` 只覆盖答案）  
  - `A2_answer_plus_weak_think`：A1 基础上，为 `<think>` token 设置很小权重（开启 `ce_loss_reweighting`）  
  - `A3_answer_plus_reg_think`：A2 基础上，对 `<think>` 应用更强 label smoothing / dropout（如已实现）  
- 具体设置（简要写明 `ce_loss_indexes`/`ce_loss_weights` 的构造方式）：



# 实验说明

- 代码更新在 exp1_loss_design 这个 branch 上
- 训练 200 个 step ，其他配置同样保持不变
- A0 已经测试过了，结果模型只会输出 think
- 先进行 A1 ，看看只监督答案，最终模型在指令遵循上是否恢复正常；在训练结束后，重新在 mindcube 上测试
    - 如果 A1 测试后模型可以正常输出文字，而不是只有 think ，说明是 CoT 部分监督过强导致的；接下来可以考虑调整 CoT 部分的 loss weight
    - 如果 A1 测试后模型可以正常输出图片，同样说明是 CoT 部分监督过强导致分布完全偏了；
    - 如果 A1 测试后模型依然只会输出 think ，说明问题在其他地方；
