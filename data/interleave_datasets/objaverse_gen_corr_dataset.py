"""Objaverse multi-view correspondence dataset for generation-side SmoothAP training.

Similar to ``objaverse_corr_dataset.py`` but produces ``vae_image`` entries
(with ``loss=0``) instead of ``vit_image``, and emits a
``gen_smoothap_data`` dict with keypoint coordinates in the VAE latent grid.
Supports N views (configurable, default 2); downstream loss enumerates
all C(N,2) pairs.

This enables the SmoothAP gradient to flow through::

    gen_smoothap_loss
      -> gen_refine_conv
      -> hat_z0
      -> llm2vae(last_hidden_state[vae_positions])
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
    """Iterable dataset that yields multi-view samples for generation-side SmoothAP training.

    Each sample produces N ``vae_image`` entries (with ``loss=0`` so they
    do NOT participate in MSE velocity prediction, pure regularisation) plus a
    ``gen_smoothap_data`` dict whose keypoint coordinates are in the VAE
    latent grid (stride 16).  The downstream loss enumerates all C(N,2) pairs.
    """

    def __init__(
        self,
        dataset_name,
        tokenizer,
        transform,
        data_dir_list,
        num_used_data=10000,
        num_keypoints=3000,
        num_views=2,
        local_rank=0,
        world_size=1,
        num_workers=8,
        data_status=None,
        poses_path="data/obj_poses.npy",
        obj_list_path="data/10k.txt",
        pose_sampling="reject",
        tar_dir=None,
        **kwargs,
    ):
        DistributedIterableDataset.__init__(
            self, dataset_name, local_rank, world_size, num_workers
        )
        self.transform = transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.num_keypoints = num_keypoints
        self.num_views = num_views
        self.pose_sampling = pose_sampling

        # Camera intrinsics (Objaverse convention)
        self.intrinsic = np.array([
            [35 * 512 / 32., 0., 256],
            [0., 35 * 512 / 32., 256],
            [0., 0., 1.],
        ])

        # Load poses
        self.poses = np.load(poses_path)

        # Pre-compute neighbor table (poses within 120° of each other)
        num_poses = self.poses.shape[0]
        self.valid_neighbors = {}
        for i in range(num_poses):
            neighbors = set()
            for j in range(num_poses):
                if i == j:
                    continue
                cos_val = np.clip(
                    (np.trace(self.poses[i][:3, :3] @ self.poses[j][:3, :3].T) - 1) / 2,
                    -1, 1,
                )
                if np.rad2deg(np.arccos(cos_val)) <= 120:
                    neighbors.add(j)
            self.valid_neighbors[i] = neighbors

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

        # Tar-based reading (optional, shared instance to avoid COW duplication)
        self.tar_reader = None
        if tar_dir is not None:
            from .objaverse_tar_reader import TarImageReader
            self.tar_reader = TarImageReader.get_shared(tar_dir)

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
        if self.tar_reader is not None:
            from .objaverse_tar_reader import load_view_from_tar
            return load_view_from_tar(
                self.tar_reader, obj_name, pose_idx,
                self.poses, self.intrinsic, self.num_keypoints,
            )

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
        """Build a sample with N views of the same object as vae_images."""
        from itertools import combinations

        obj_name = self.obj_names[obj_index]
        num_poses = self.poses.shape[0]
        N = self.num_views

        # 1) Pick N different poses with all pairwise angles <= 120°
        if num_poses < N:
            return {}

        if self.pose_sampling == "greedy":
            first = np.random.randint(num_poses)
            selected = [first]
            candidates = self.valid_neighbors[first].copy()
            for _ in range(N - 1):
                if not candidates:
                    break
                pick = int(np.random.choice(list(candidates)))
                selected.append(pick)
                candidates = candidates & self.valid_neighbors[pick]
                candidates -= set(selected)
            if len(selected) < N:
                return {}
            pose_indices = np.array(selected)
        else:  # "reject" — original behaviour
            max_pose_retries = 100
            pose_indices = None
            for _ in range(max_pose_retries):
                candidate = np.random.choice(num_poses, size=N, replace=False)
                valid = True
                for i, j in combinations(range(N), 2):
                    rot_i = self.poses[candidate[i]][:3, :3]
                    rot_j = self.poses[candidate[j]][:3, :3]
                    cos_val = np.clip((np.trace(rot_i @ rot_j.T) - 1) / 2, -1.0, 1.0)
                    if np.rad2deg(np.arccos(cos_val)) > 120:
                        valid = False
                        break
                if valid:
                    pose_indices = candidate
                    break
            if pose_indices is None:
                return {}

        # 3) Load N views
        views = []
        for idx in pose_indices:
            v = self._load_view(obj_name, idx)
            if v is None:
                return {}
            views.append(v)

        # 4) Build data dict
        data = self._init_data()

        # Placeholder text (no loss)
        data = self._add_text(data, "Multiview correspondence sample.",
                              need_loss=False, enable_cfg=False)

        latent_dims = []
        scaled_kp2d_list = []
        kp3d_list = []
        orig_h, orig_w = 512, 512  # Objaverse renders are 512×512

        for pil_img, kp2d, kp3d in views:
            # vae_image with loss=0: no MSE, only SmoothAP uses these
            data['sequence_plan'].append({
                'type': 'vae_image',
                'enable_cfg': 0,
                'loss': 0,
                'special_token_loss': 0,
                'special_token_label': None,
            })
            image_tensor = self.transform(pil_img)
            h_img, w_img = image_tensor.shape[1:]
            lh, lw = h_img // 16, w_img // 16
            data['num_tokens'] += lh * lw
            data['image_tensor_list'].append(image_tensor)
            latent_dims.append((lh, lw))

            # Scale keypoints from pixel space to latent grid coordinates
            scaled = kp2d.copy()
            scaled[:, 0] *= lw / orig_w   # x
            scaled[:, 1] *= lh / orig_h   # y
            scaled_kp2d_list.append(torch.from_numpy(scaled).float())
            kp3d_list.append(torch.from_numpy(kp3d).float())

        data['gen_smoothap_data'] = {
            'num_views': N,
            'pts2d_list': scaled_kp2d_list,   # list of N × (K, 2) tensors
            'pts3d_list': kp3d_list,           # list of N × (K, 3) tensors
            'latent_dims': latent_dims,        # list of N × (lh, lw) tuples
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
