"""Shared Objaverse geometry helpers used by correspondence-style datasets."""

import numpy as np


def img_coord_to_obj_coord(kp2d, depth, intrinsic, pose_obj2cam):
    """Back-project 2-D keypoints to 3-D object coordinates."""
    inv_k = np.linalg.inv(intrinsic[:3, :3])
    kp2d = kp2d[:, :2]
    kp2d = np.concatenate((kp2d, np.ones((kp2d.shape[0], 1))), 1)

    kp2d_int = np.round(kp2d).astype(int)[:, :2]
    kp_depth = depth[kp2d_int[:, 1], kp2d_int[:, 0]]

    kp2d_cam = np.expand_dims(kp_depth, 1) * kp2d
    kp3d_cam = np.dot(inv_k, kp2d_cam.T).T

    kp3d_cam_pad1 = np.concatenate(
        (kp3d_cam, np.ones((kp2d_cam.shape[0], 1))), 1
    ).T
    kp3d_obj = np.dot(np.linalg.inv(pose_obj2cam), kp3d_cam_pad1).T
    return kp3d_obj[:, :3]
