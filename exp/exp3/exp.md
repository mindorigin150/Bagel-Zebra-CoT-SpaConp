# 实验目的

探究混合我们的语料和简单指令遵循数据后，是否可以改善模型指令遵循问题


- `C_mode`（选一）：
  - `C0_co3d_only`：仅 CO3D interleaved 数据（当前 think_trace）  
  - `C1_co3d_plus_instr`：CO3D + 少量通用指令数据（注明大致比例，如 9:1）  
  - `C2_co3d_plus_instr_plus_img`：C1 + 少量原 Bagel 文生图任务（注明比例）  
  - `C3_custom_mix`：自定义混合策略（在下方详细说明）  
- 数据配置（引用 YAML 文件 + 简述各组数据权重）：


# 实验说明

- 代码更新在 exp3_mix 这个 branch 上
- 训练 200 个 step ，其他配置同样不变
- 先进行 C1 ，看看在混合 $10\%$ 的简单指令遵循语料后，模型是否在指令遵循上恢复正常；
    - 如果模型不是只会输出 think 了，说明可以改善；