"""Bilinear interpolation from patch-level ViT features to per-keypoint descriptors.

Ported from ``reference/3DCorrEnhance/utils/functions.py:49-70``.
"""

import torch
import torch.nn.functional as F


def sigmoid(tensor, temp=1.0):
    """Temperature-controlled sigmoid (reference: utils/functions.py:18-27)."""
    exponent = -tensor / temp
    exponent = torch.clamp(exponent, min=-50, max=50)
    return 1.0 / (1.0 + torch.exp(exponent))


def interpolate_features(descriptors, pts, h, w, normalize=True, patch_size=14, stride=14):
    """Bilinear-interpolate patch features at sub-pixel keypoint locations.

    Args:
        descriptors: ``(B, C, H_patches, W_patches)`` — descriptor feature map.
        pts: ``(B, N, 2)`` — pixel coordinates ``(x, y)`` in the *resized*
             image space (i.e. ``H_patches * patch_size × W_patches * patch_size``).
        h, w: image height / width that correspond to the patch grid
              (``= H_patches * patch_size, W_patches * patch_size``).
        normalize: L2-normalise the output along the channel dim.
        patch_size: ViT patch size.
        stride: ViT stride (usually same as *patch_size*).

    Returns:
        ``(B, C, N)`` — interpolated (and optionally normalised) descriptors.
    """
    last_coord_h = ((h - patch_size) // stride) * stride + (patch_size / 2)
    last_coord_w = ((w - patch_size) // stride) * stride + (patch_size / 2)
    ah = 2 / (last_coord_h - (patch_size / 2))
    aw = 2 / (last_coord_w - (patch_size / 2))
    bh = 1 - last_coord_h * 2 / (last_coord_h - (patch_size / 2))
    bw = 1 - last_coord_w * 2 / (last_coord_w - (patch_size / 2))

    a = torch.tensor([[aw, ah]]).to(pts).float()
    b = torch.tensor([[bw, bh]]).to(pts).float()
    keypoints = a * pts + b

    # Expand dimensions for grid sampling
    keypoints = keypoints.unsqueeze(-3)  # (B, 1, N, 2)

    # Bilinear sampling
    interpolated = F.grid_sample(descriptors, keypoints, align_corners=True, padding_mode='border')

    # interpolated: (B, C, 1, N) → (B, C, N)
    interpolated = interpolated.squeeze(-2)

    return F.normalize(interpolated, dim=1) if normalize else interpolated
