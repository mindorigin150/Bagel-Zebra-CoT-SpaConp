#!/usr/bin/env python3
"""
验证脚本：对比我们的 SmoothAP 实现与参考代码（3DCorrEnhance）的数值一致性。

运行方式：
    cd /data1/Bagel-Zebra-CoT-SpaConp
    python tests/test_smoothap_consistency.py

原理：
    用完全相同的随机输入，分别跑参考代码的逻辑和我们的实现，
    比较每一步的中间结果和最终 loss 值是否完全一致（误差 < 1e-6）。
"""

import sys
import os
import torch
import torch.nn.functional as F

# Ensure project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ====================================================================
# 第一部分：直接从参考代码复制过来的函数，一个字都不改
# ====================================================================

def ref_sigmoid(tensor, temp=1.0):
    """原封不动来自 reference/3DCorrEnhance/utils/functions.py:18-27"""
    exponent = -tensor / temp
    exponent = torch.clamp(exponent, min=-50, max=50)
    y = 1.0 / (1.0 + torch.exp(exponent))
    return y


def ref_interpolate_features(descriptors, pts, h, w, normalize=True, patch_size=14, stride=14):
    """原封不动来自 reference/3DCorrEnhance/utils/functions.py:49-70"""
    last_coord_h = ( (h - patch_size) // stride ) * stride + (patch_size / 2)
    last_coord_w = ( (w - patch_size) // stride ) * stride + (patch_size / 2)
    ah = 2 / (last_coord_h - (patch_size / 2))
    aw = 2 / (last_coord_w - (patch_size / 2))
    bh = 1 - last_coord_h * 2 / ( last_coord_h - ( patch_size / 2 ))
    bw = 1 - last_coord_w * 2 / ( last_coord_w - ( patch_size / 2 ))
    a = torch.tensor([[aw, ah]]).to(pts).float()
    b = torch.tensor([[bw, bh]]).to(pts).float()
    keypoints = a * pts + b
    keypoints = keypoints.unsqueeze(-3)
    interpolated_features = F.grid_sample(descriptors, keypoints, align_corners=True, padding_mode='border')
    interpolated_features = interpolated_features.squeeze(-2)
    return F.normalize(interpolated_features, dim=1) if normalize else interpolated_features


def ref_smoothap_loss(desc_1, desc_2, pts3d_1, pts3d_2,
                      thresh3d_pos=5e-3, thres3d_neg=0.1):
    """原封不动来自 reference/3DCorrEnhance/finetune.py:201-219"""
    kp3d_dist = torch.cdist(pts3d_1, pts3d_2)
    sim = torch.bmm(desc_1, desc_2.transpose(-1, -2))
    pos_idxs = torch.nonzero(kp3d_dist < thresh3d_pos, as_tuple=False)
    pos_sim = sim[pos_idxs[:, 0], pos_idxs[:, 1], pos_idxs[:, 2]]
    rpos = ref_sigmoid(pos_sim - 1., temp=0.01) + 1
    neg_mask = kp3d_dist[pos_idxs[:, 0], pos_idxs[:, 1]] > thres3d_neg
    rall = rpos + torch.sum(ref_sigmoid(sim[pos_idxs[:, 0], pos_idxs[:, 1]] - 1., temp=0.01) * neg_mask.float(), -1)
    ap1 = rpos / rall
    rpos = ref_sigmoid(1. - pos_sim, temp=0.01) + 1
    neg_mask = kp3d_dist[pos_idxs[:, 0], pos_idxs[:, 1]] > thres3d_neg
    rall = rpos + torch.sum(ref_sigmoid(sim[pos_idxs[:, 0], pos_idxs[:, 1]] - pos_sim[:, None].repeat(1, sim.shape[-1]), temp=0.01) * neg_mask.float(), -1)
    ap2 = rpos / rall
    ap = (ap1 + ap2) / 2
    loss = torch.mean(1. - ap)
    return loss, kp3d_dist, sim, pos_idxs, ap1, ap2


# ====================================================================
# 第二部分：导入我们的实现
# ====================================================================

from modeling.bagel.interpolate_features import sigmoid as our_sigmoid
from modeling.bagel.interpolate_features import interpolate_features as our_interpolate_features
from train.losses.smoothap_loss import _sigmoid as our_loss_sigmoid
from train.losses.smoothap_loss import SmoothAPLoss


# ====================================================================
# 第三部分：逐个对比测试
# ====================================================================

def check_close(name, a, b, atol=1e-6):
    """比较两个 tensor，打印结果"""
    if a.shape != b.shape:
        print(f"  ✗ {name}: shape 不一致！ {a.shape} vs {b.shape}")
        return False
    diff = (a - b).abs().max().item()
    ok = diff < atol
    status = "✓" if ok else "✗"
    print(f"  {status} {name}: max_diff = {diff:.2e}" + ("" if ok else f"  (阈值 {atol})"))
    return ok


def test_sigmoid():
    """测试 sigmoid 函数"""
    print("\n" + "=" * 60)
    print("TEST 1: sigmoid 函数对比")
    print("=" * 60)

    torch.manual_seed(42)
    x = torch.randn(100)

    for temp in [0.01, 0.1, 1.0]:
        ref_out = ref_sigmoid(x, temp=temp)
        our_out_1 = our_sigmoid(x, temp=temp)
        our_out_2 = our_loss_sigmoid(x, temp=temp)
        ok1 = check_close(f"interpolate_features.sigmoid (temp={temp})", ref_out, our_out_1)
        ok2 = check_close(f"smoothap_loss._sigmoid     (temp={temp})", ref_out, our_out_2)
        if not (ok1 and ok2):
            return False
    return True


def test_interpolate_features():
    """测试特征插值函数"""
    print("\n" + "=" * 60)
    print("TEST 2: interpolate_features 函数对比")
    print("=" * 60)

    torch.manual_seed(42)

    # 模拟 refine_conv 后的 patch 特征
    B, C, H_patch, W_patch = 2, 1152, 36, 36
    descriptors = torch.randn(B, C, H_patch, W_patch)

    # 模拟关键点坐标
    N = 100
    pts = torch.rand(B, N, 2) * torch.tensor([W_patch * 14.0, H_patch * 14.0])

    h, w = H_patch * 14, W_patch * 14

    for normalize in [True, False]:
        ref_out = ref_interpolate_features(descriptors, pts, h, w, normalize=normalize)
        our_out = our_interpolate_features(descriptors, pts, h, w, normalize=normalize)
        ok = check_close(f"interpolate (normalize={normalize})", ref_out, our_out)
        if not ok:
            return False

    # 验证形状
    print(f"  输出形状: {our_out.shape} (期望: ({B}, {C}, {N}))")
    return True


def test_smoothap_loss():
    """测试 SmoothAP Loss 计算"""
    print("\n" + "=" * 60)
    print("TEST 3: SmoothAP Loss 完整计算对比")
    print("=" * 60)

    torch.manual_seed(42)

    B, K, C = 2, 50, 128  # 用小 C 加速
    desc_1 = F.normalize(torch.randn(B, K, C), dim=-1)
    desc_2 = F.normalize(torch.randn(B, K, C), dim=-1)

    # 构造 3D 点：让一些点足够近（成为正样本对）
    pts3d_base = torch.randn(B, K, 3) * 0.5
    pts3d_1 = pts3d_base.clone()
    # 前 20 个点在两个 view 中几乎相同（距离 < 5e-3）
    pts3d_2 = pts3d_base.clone()
    pts3d_2[:, :20, :] += torch.randn(B, 20, 3) * 0.001  # 非常近
    pts3d_2[:, 20:, :] += torch.randn(B, K - 20, 3) * 0.5  # 很远

    # --- 参考实现 ---
    ref_loss, ref_dist, ref_sim, ref_pos_idxs, ref_ap1, ref_ap2 = ref_smoothap_loss(
        desc_1, desc_2, pts3d_1, pts3d_2
    )

    # --- 我们的实现 ---
    loss_fn = SmoothAPLoss(temperature=0.01, pos_thresh=5e-3, neg_thresh=0.1)
    loss_raw = {
        "smoothap": {
            "desc_1": desc_1,
            "desc_2": desc_2,
            "pts3d_1": pts3d_1,
            "pts3d_2": pts3d_2,
        }
    }
    our_loss = loss_fn.compute(loss_raw, context={})

    # 对比最终 loss
    ok = check_close("最终 loss 值", ref_loss, our_loss)

    print(f"\n  参考 loss = {ref_loss.item():.6f}")
    print(f"  我们 loss = {our_loss.item():.6f}")
    print(f"  正样本对数量 = {ref_pos_idxs.shape[0]}")

    return ok


def test_smoothap_loss_no_positives():
    """测试没有正样本对时的行为"""
    print("\n" + "=" * 60)
    print("TEST 4: SmoothAP Loss — 无正样本对")
    print("=" * 60)

    torch.manual_seed(42)
    B, K, C = 1, 10, 64
    desc_1 = F.normalize(torch.randn(B, K, C), dim=-1)
    desc_2 = F.normalize(torch.randn(B, K, C), dim=-1)
    # 所有 3D 点都很远，不会产生正样本对
    pts3d_1 = torch.randn(B, K, 3) * 10
    pts3d_2 = torch.randn(B, K, 3) * 10 + 100  # 远离

    loss_fn = SmoothAPLoss(temperature=0.01, pos_thresh=5e-3, neg_thresh=0.1)
    loss_raw = {
        "smoothap": {
            "desc_1": desc_1,
            "desc_2": desc_2,
            "pts3d_1": pts3d_1,
            "pts3d_2": pts3d_2,
        }
    }
    our_loss = loss_fn.compute(loss_raw, context={})

    ok = our_loss.item() == 0.0
    print(f"  {'✓' if ok else '✗'} 无正样本时 loss = {our_loss.item()} (期望 0.0)")
    return ok


def test_smoothap_loss_none():
    """测试 smoothap 数据为 None 时返回 None"""
    print("\n" + "=" * 60)
    print("TEST 5: SmoothAP Loss — 数据为 None")
    print("=" * 60)

    loss_fn = SmoothAPLoss()
    result = loss_fn.compute({"smoothap": None}, context={})
    ok1 = result is None
    print(f"  {'✓' if ok1 else '✗'} smoothap=None 时返回 None: {result}")

    result2 = loss_fn.compute({}, context={})
    ok2 = result2 is None
    print(f"  {'✓' if ok2 else '✗'} 字典中无 smoothap 键时返回 None: {result2}")

    return ok1 and ok2


def test_smoothap_gradient():
    """测试梯度是否能正确回传"""
    print("\n" + "=" * 60)
    print("TEST 6: SmoothAP Loss — 梯度回传")
    print("=" * 60)

    torch.manual_seed(42)
    B, K, C = 1, 30, 64
    desc_1 = F.normalize(torch.randn(B, K, C), dim=-1)
    desc_2 = F.normalize(torch.randn(B, K, C), dim=-1)
    desc_1.requires_grad_(True)
    desc_2.requires_grad_(True)

    pts3d_base = torch.randn(B, K, 3) * 0.5
    pts3d_1 = pts3d_base.clone()
    pts3d_2 = pts3d_base.clone()
    pts3d_2[:, :10, :] += torch.randn(B, 10, 3) * 0.001

    loss_fn = SmoothAPLoss(temperature=0.01, pos_thresh=5e-3, neg_thresh=0.1)
    loss_raw = {
        "smoothap": {
            "desc_1": desc_1,
            "desc_2": desc_2,
            "pts3d_1": pts3d_1,
            "pts3d_2": pts3d_2,
        }
    }
    loss = loss_fn.compute(loss_raw, context={})
    loss.backward()

    ok1 = desc_1.grad is not None and desc_1.grad.abs().sum() > 0
    ok2 = desc_2.grad is not None and desc_2.grad.abs().sum() > 0
    print(f"  {'✓' if ok1 else '✗'} desc_1 梯度存在且非零: grad_norm = {desc_1.grad.norm().item():.6f}")
    print(f"  {'✓' if ok2 else '✗'} desc_2 梯度存在且非零: grad_norm = {desc_2.grad.norm().item():.6f}")

    return ok1 and ok2


def test_lora_module():
    """测试 LoRA 模块"""
    print("\n" + "=" * 60)
    print("TEST 7: LoRA 模块")
    print("=" * 60)

    import torch.nn as nn
    from modeling.bagel.lora_siglip import LoRALinear

    original = nn.Linear(1152, 1152)
    # 冻结原始权重
    for p in original.parameters():
        p.requires_grad = False

    lora = LoRALinear(original, r=4)

    # 检查初始状态：lora_b 全零 → 输出与原始一致
    x = torch.randn(1, 5, 1152)
    with torch.no_grad():
        out_orig = original(x)
        out_lora = lora(x)
    ok1 = check_close("初始输出一致（lora_b=0）", out_orig, out_lora)

    # 检查梯度：只有 LoRA 参数有梯度
    loss = lora(x).sum()
    loss.backward()
    ok2 = lora.lora_a.weight.grad is not None
    ok3 = lora.lora_b.weight.grad is not None
    ok4 = lora.original.weight.grad is None  # 冻结的
    print(f"  {'✓' if ok2 else '✗'} lora_a 有梯度")
    print(f"  {'✓' if ok3 else '✗'} lora_b 有梯度")
    print(f"  {'✓' if ok4 else '✗'} 原始权重无梯度（已冻结）")

    # 参数量检查
    lora_params = sum(p.numel() for p in [lora.lora_a.weight, lora.lora_b.weight])
    expected = 1152 * 4 + 4 * 1152  # = 9216
    ok5 = lora_params == expected
    print(f"  {'✓' if ok5 else '✗'} LoRA 参数量: {lora_params} (期望 {expected})")

    return ok1 and ok2 and ok3 and ok4 and ok5


# ====================================================================
# 第四部分：运行所有测试
# ====================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("SmoothAP 实现一致性验证")
    print("对比对象: reference/3DCorrEnhance/")
    print("=" * 60)

    results = []
    results.append(("sigmoid 函数", test_sigmoid()))
    results.append(("interpolate_features 函数", test_interpolate_features()))
    results.append(("SmoothAP Loss 完整计算", test_smoothap_loss()))
    results.append(("SmoothAP Loss 无正样本", test_smoothap_loss_no_positives()))
    results.append(("SmoothAP Loss None 处理", test_smoothap_loss_none()))
    results.append(("SmoothAP Loss 梯度回传", test_smoothap_gradient()))
    results.append(("LoRA 模块", test_lora_module()))

    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    all_pass = True
    for name, ok in results:
        status = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {status}  {name}")
        if not ok:
            all_pass = False

    print()
    if all_pass:
        print("全部通过 ✓")
        sys.exit(0)
    else:
        print("有测试失败 ✗")
        sys.exit(1)
