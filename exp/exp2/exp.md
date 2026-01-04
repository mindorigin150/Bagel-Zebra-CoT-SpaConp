# 实验目的

探究冻结生成部分后，模型生图能力是否还会被破坏


- `B_mode`：
  - `B0_full_finetune`：理解 + 生成全开，全参更新（baseline）  
  - `B1_und_only`：只训视觉理解/语言分支，生成头与相关层冻结或 `visual_gen=False`  
  - `B2_high_layers_only`：只解冻上层（或使用 LoRA），底层/embedding/生成头冻结  
  - `B3_high_layers_small_lr`：在 B2 的基础上进一步减小学习率 / steps  
- 具体设置（说明哪些模块冻结/LoRA、使用的学习率和 total_steps）：



# 实验说明

- 代码更新在 exp2_freeze_gen 这个branch 上
- 训练 200 个 step ，其他配置都保持不变
- B0 就是现在的，作为 baseline ；
- 先进行 B1 ，冻结生成部分，训练完后测 mindcube 
    - 如果测试后可以正常生图，说明 baseline 在训练中严重损坏了生成能力；