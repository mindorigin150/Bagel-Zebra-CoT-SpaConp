"""Objaverse multi-view correspondence dataset for generation-side SmoothAP training.

Similar to ``objaverse_corr_dataset.py`` but produces ``vae_image`` entries
(with MSE loss enabled) instead of ``vit_image``, and emits a
``gen_smoothap_data`` dict with keypoint coordinates in the VAE latent grid.

This enables the SmoothAP gradient to flow through::

    gen_smoothap_loss
      -> gen_refine_conv
      -> last_hidden_state[vae_positions]
      -> LLM layers
      -> vae2llm / time_embedder
"""

import os
import traceback

import cv2
import numpy as np
import torch
from PIL import Image

from .interleave_t2i_dataset import InterleavedBaseIterableDataset
from ..distributed_iterable_dataset import DistributedIterableDataset
from .objaverse_corr_dataset import _img_coord_2_obj_coord


class ObjaverseGenCorrIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):
    """Iterable dataset that yields multi-view pairs for generation-side SmoothAP training.

    Each sample produces two ``vae_image`` entries (with ``loss=1`` so they
    participate in MSE velocity prediction) plus a ``gen_smoothap_data`` dict
    whose keypoint coordinates are in the VAE latent grid (stride 16).
    """

    def __init__(
        self,
        dataset_name,
        tokenizer,
        transform,
        data_dir_list,
        num_used_data=10000,
        num_keypoints=3000,
        local_rank=0,
        world_size=1,
        num_workers=8,
        data_status=None,
        poses_path="data/obj_poses.npy",
        obj_list_path="data/10k.txt",
        **kwargs,
    ):
        DistributedIterableDataset.__init__(
            self, dataset_name, local_rank, world_size, num_workers
        )
        self.transform = transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.num_keypoints = num_keypoints

        # Camera intrinsics (Objaverse convention)
        self.intrinsic = np.array([
            [35 * 512 / 32., 0., 256],
            [0., 35 * 512 / 32., 256],
            [0., 0., 1.],
        ])

        # Load poses
        self.poses = np.load(poses_path)

        # Object list
        with open(obj_list_path, "r") as f:
            all_obj_names = [line.strip() for line in f.readlines()]
        if isinstance(num_used_data, list):
            num_used_data = num_used_data[0]
        if num_used_data is not None and str(num_used_data) != "None":
            all_obj_names = all_obj_names[: int(num_used_data)]
        self.obj_names = all_obj_names

        # Root data directory
        self.data_dir = data_dir_list[0] if isinstance(data_dir_list, list) else data_dir_list

        # Build a flat list of (obj_name_index, ) so DistributedIterableDataset
        # can shard by object.
        self.data_paths = list(range(len(self.obj_names)))
        self.set_epoch()

    # ------------------------------------------------------------------
    # Core: load one view
    # ------------------------------------------------------------------
    def _load_view(self, obj_name, pose_idx):
        """Return RGB PIL image, 2-D keypoints, 3-D keypoints for one view.

        Returns ``None`` when the image file is missing or the mask has no
        foreground pixels.
        """
        rgb_path = os.path.join(self.data_dir, obj_name, f"color_{pose_idx:06d}.png")
        depth_path = os.path.join(self.data_dir, obj_name, f"depth_{pose_idx:06d}.png")
        mask_path = os.path.join(self.data_dir, obj_name, f"mask_{pose_idx:06d}.png")

        if not os.path.isfile(rgb_path) or not os.path.isfile(depth_path) or not os.path.isfile(mask_path):
            return None

        rgb = cv2.imread(rgb_path)
        if rgb is None:
            return None
        rgb = rgb[..., ::-1].copy()  # BGR -> RGB

        depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        if depth is None:
            return None
        depth = depth / 1000.0

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None

        # Sample keypoints from mask
        keypoints2d = np.stack(np.where(mask > 0), -1)[:, ::-1]  # (N, 2) x,y
        if len(keypoints2d) == 0:
            return None
        replace = len(keypoints2d) < self.num_keypoints
        chosen = np.random.choice(len(keypoints2d), self.num_keypoints, replace=replace)
        keypoints2d = keypoints2d[chosen].astype(np.float32)

        pose = self.poses[pose_idx]
        keypoints3d = _img_coord_2_obj_coord(keypoints2d, depth, self.intrinsic, pose)

        pil_image = Image.fromarray(rgb)
        return pil_image, keypoints2d, keypoints3d.astype(np.float32)

    # ------------------------------------------------------------------
    # parse_row: produce a sample dict
    # ------------------------------------------------------------------
    def parse_row(self, obj_index):
        """Build a sample with two views of the same object as vae_images."""
        obj_name = self.obj_names[obj_index]
        num_poses = self.poses.shape[0]

        # Pick two different poses
        i1 = np.random.randint(num_poses)
        i2 = np.random.randint(num_poses)
        while i2 == i1:
            i2 = np.random.randint(num_poses)

        # Filter by relative angle (skip pairs > 120 deg)
        rot1 = self.poses[i1][:3, :3]
        rot2 = self.poses[i2][:3, :3]
        angle = np.rad2deg(
            np.arccos(np.clip((np.trace(rot1 @ rot2.T) - 1) / 2, -1.0, 1.0))
        )
        if angle > 120:
            return {}

        view1 = self._load_view(obj_name, i1)
        if view1 is None:
            return {}
        pil_1, kp2d_1, kp3d_1 = view1

        view2 = self._load_view(obj_name, i2)
        if view2 is None:
            return {}
        pil_2, kp2d_2, kp3d_2 = view2

        # Build data dict using base-class helpers
        data = self._init_data()

        # Placeholder text (no loss)
        data = self._add_text(data, "Multiview correspondence sample.", need_loss=False, enable_cfg=False)

        # View 1 as vae_image (loss=0: no MSE, only SmoothAP uses these)
        data['sequence_plan'].append({
            'type': 'vae_image',
            'enable_cfg': 0,
            'loss': 0,
            'special_token_loss': 0,
            'special_token_label': None,
        })
        image_tensor_1 = self.transform(pil_1)
        h1_img, w1_img = image_tensor_1.shape[1:]
        latent_h_1 = h1_img // 16
        latent_w_1 = w1_img // 16
        data['num_tokens'] += latent_h_1 * latent_w_1
        data['image_tensor_list'].append(image_tensor_1)

        # View 2 as vae_image (loss=0: no MSE, only SmoothAP uses these)
        data['sequence_plan'].append({
            'type': 'vae_image',
            'enable_cfg': 0,
            'loss': 0,
            'special_token_loss': 0,
            'special_token_label': None,
        })
        image_tensor_2 = self.transform(pil_2)
        h2_img, w2_img = image_tensor_2.shape[1:]
        latent_h_2 = h2_img // 16
        latent_w_2 = w2_img // 16
        data['num_tokens'] += latent_h_2 * latent_w_2
        data['image_tensor_list'].append(image_tensor_2)

        # Scale keypoints from original 512x512 pixel space to latent grid coordinates
        orig_h, orig_w = 512, 512  # Objaverse renders are 512x512
        scaled_kp2d_1 = kp2d_1.copy()
        scaled_kp2d_1[:, 0] *= latent_w_1 / orig_w  # x
        scaled_kp2d_1[:, 1] *= latent_h_1 / orig_h  # y

        scaled_kp2d_2 = kp2d_2.copy()
        scaled_kp2d_2[:, 0] *= latent_w_2 / orig_w
        scaled_kp2d_2[:, 1] *= latent_h_2 / orig_h

        data['gen_smoothap_data'] = {
            'pts2d_1': torch.from_numpy(scaled_kp2d_1).float(),
            'pts2d_2': torch.from_numpy(scaled_kp2d_2).float(),
            'pts3d_1': torch.from_numpy(kp3d_1).float(),
            'pts3d_2': torch.from_numpy(kp3d_2).float(),
            'latent_h_1': latent_h_1,
            'latent_w_1': latent_w_1,
            'latent_h_2': latent_h_2,
            'latent_w_2': latent_w_2,
        }

        return data

    # ------------------------------------------------------------------
    # Iterator
    # ------------------------------------------------------------------
    def __iter__(self):
        data_paths_per_worker, worker_id = self.get_data_paths_per_worker()
        if self.data_status is not None:
            row_start_id = self.data_status[worker_id] + 1
        else:
            row_start_id = 0

        print(
            f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: "
            f"resuming data at row#{row_start_id}"
        )

        while True:
            data_paths_per_worker_ = data_paths_per_worker[row_start_id:]
            for row_idx, obj_index in enumerate(data_paths_per_worker_, start=row_start_id):
                try:
                    data = self.parse_row(obj_index)
                    if len(data) == 0:
                        continue

                    data['data_indexes'] = {
                        "data_indexes": row_idx,
                        "worker_id": worker_id,
                        "dataset_name": self.dataset_name,
                    }
                    yield data

                except Exception as e:
                    print(f"Error processing Objaverse gen_corr obj#{obj_index}: {e}")
                    traceback.print_exc()
                    continue

            row_start_id = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
