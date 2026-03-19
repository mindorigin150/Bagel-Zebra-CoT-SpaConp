"""Objaverse conditional multi-view generation dataset (Experiment B).

Input: M condition views (vit_image, loss=0) + target camera poses
Output: N generated views (vae_image, loss=1 with MSE)

- M condition views → ViT → refine_conv → smoothap_data (among M views)
- N generated views → LLM hidden → gen_refine_conv → gen_smoothap_data (among N views)
- Camera pose encoding: 'text' (zero model change) or 'token' (pose_proj Linear)

Data layout (on disk)::

    <data_dir>/
        <obj_name>/
            color_XXXXXX.png    (512×512 RGB)
            depth_XXXXXX.png    (512×512 uint16, mm)
            mask_XXXXXX.png     (512×512 grayscale)
"""

import os
import traceback
from itertools import combinations

import cv2
import numpy as np
import torch
from PIL import Image

from .interleave_t2i_dataset import InterleavedBaseIterableDataset
from ..distributed_iterable_dataset import DistributedIterableDataset
from .objaverse_corr_dataset import _img_coord_2_obj_coord


def _pose_to_text(R_rel, t_rel):
    """Convert relative rotation/translation to a human-readable string.

    Args:
        R_rel: (3, 3) relative rotation matrix (R_target @ R_cond0.T)
        t_rel: (3,) relative translation vector (t_target - t_cond0)

    Returns:
        A string describing the relative pose.
    """
    from scipy.spatial.transform import Rotation
    ax, ay, az = Rotation.from_matrix(R_rel).as_rotvec(degrees=True)
    return (
        f"Generate a novel view. Relative rotation from reference: "
        f"axis_x={ax:.1f}\u00b0, axis_y={ay:.1f}\u00b0, axis_z={az:.1f}\u00b0. "
        f"Translation: x={t_rel[0]:.2f}, y={t_rel[1]:.2f}, z={t_rel[2]:.2f}."
    )


class ObjaverseCondGenIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):
    """Iterable dataset for conditional multi-view generation training.

    Produces M ``vit_image`` entries (condition views, loss=0) followed by
    N pose descriptions and N ``vae_image`` entries (generation targets, loss=1).

    Args:
        num_cond_views: M, number of condition views (ViT side).
        num_gen_views: N, number of generation target views (VAE side).
        num_keypoints: Number of keypoints to sample per view.
        pose_encoding: 'text' for natural-language pose description (zero model
            change) or 'token' for a learned <|pose|> token embedding.
        pose_dim: Dimension of the raw pose vector (default 12, flattened
            first 3 rows of the 4×4 extrinsic matrix).
    """

    def __init__(
        self,
        dataset_name,
        tokenizer,
        transform,
        vit_transform,
        data_dir_list,
        num_used_data=10000,
        num_cond_views=1,
        num_gen_views=2,
        num_keypoints=3000,
        pose_encoding='token',
        pose_dim=12,
        local_rank=0,
        world_size=1,
        num_workers=8,
        data_status=None,
        poses_path="data/obj_poses.npy",
        obj_list_path="data/10k.txt",
        pose_sampling="reject",
        **kwargs,
    ):
        DistributedIterableDataset.__init__(
            self, dataset_name, local_rank, world_size, num_workers
        )
        self.transform = transform          # for VAE / generation side
        self.vit_transform = vit_transform  # for ViT / understanding side
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.num_cond_views = num_cond_views
        self.num_gen_views = num_gen_views
        self.num_keypoints = num_keypoints
        self.pose_encoding = pose_encoding
        self.pose_dim = pose_dim
        self.pose_sampling = pose_sampling
        print(f"[ObjaverseCondGen] pose_encoding={self.pose_encoding!r}, "
              f"num_cond_views={num_cond_views}, num_gen_views={num_gen_views}, "
              f"pose_sampling={self.pose_sampling!r}")

        # Camera intrinsics (Objaverse convention)
        self.intrinsic = np.array([
            [35 * 512 / 32., 0., 256],
            [0., 35 * 512 / 32., 256],
            [0., 0., 1.],
        ])

        # Load camera poses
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

        self.data_paths = list(range(len(self.obj_names)))
        self.set_epoch()

    # ------------------------------------------------------------------
    # Core: load one view
    # ------------------------------------------------------------------
    def _load_view(self, obj_name, pose_idx):
        """Return (PIL image, kp2d, kp3d) for one view, or None on failure."""
        rgb_path = os.path.join(self.data_dir, obj_name, f"color_{pose_idx:06d}.png")
        depth_path = os.path.join(self.data_dir, obj_name, f"depth_{pose_idx:06d}.png")
        mask_path = os.path.join(self.data_dir, obj_name, f"mask_{pose_idx:06d}.png")

        if (not os.path.isfile(rgb_path)
                or not os.path.isfile(depth_path)
                or not os.path.isfile(mask_path)):
            return None

        rgb = cv2.imread(rgb_path)
        if rgb is None:
            return None
        rgb = rgb[..., ::-1].copy()  # BGR → RGB

        depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        if depth is None:
            return None
        depth = depth / 1000.0

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None

        keypoints2d = np.stack(np.where(mask > 0), -1)[:, ::-1]  # (N, 2) x, y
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
    # parse_row: produce one sample dict
    # ------------------------------------------------------------------
    def parse_row(self, obj_index):
        """Build a sample with M condition views and N generation target views."""
        M = self.num_cond_views
        N = self.num_gen_views
        Total = M + N

        obj_name = self.obj_names[obj_index]
        num_poses = self.poses.shape[0]

        if num_poses < Total:
            return {}

        # 1) Select M+N non-overlapping poses; all pairwise angles ≤ 120°
        if self.pose_sampling == "greedy":
            first = np.random.randint(num_poses)
            selected = [first]
            candidates = self.valid_neighbors[first].copy()
            for _ in range(Total - 1):
                if not candidates:
                    break
                pick = int(np.random.choice(list(candidates)))
                selected.append(pick)
                candidates = candidates & self.valid_neighbors[pick]
                candidates -= set(selected)
            if len(selected) < Total:
                return {}
            pose_indices = np.array(selected)
        else:  # "reject" — original behaviour
            max_pose_retries = 100
            pose_indices = None
            for _ in range(max_pose_retries):
                candidate = np.random.choice(num_poses, size=Total, replace=False)
                valid = True
                for i, j in combinations(range(Total), 2):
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

        # 2) Independently load M+N views (each independently samples kp2d/kp3d)
        views = []
        for idx in pose_indices:
            v = self._load_view(obj_name, idx)
            if v is None:
                return {}
            views.append(v)  # (PIL, kp2d[K,2], kp3d[K,3])

        data = self._init_data()
        orig_h, orig_w = 512, 512

        # Placeholder text — task context; enable_cfg=True so it participates
        # in classifier-free guidance dropout during generation training.
        data = self._add_text(data, "Given the reference view, generate the novel view.", need_loss=False, enable_cfg=True)

        # 3a) M condition views (vit_image, loss=0)
        patch_dims_cond = []
        scaled_kp2d_cond = []
        kp3d_cond = []

        for i in range(M):
            pil_img, kp2d, kp3d = views[i]
            data['sequence_plan'].append({
                'type': 'vit_image',
                'enable_cfg': 0,
                'loss': 0,
                'special_token_loss': 0,
                'special_token_label': None,
            })
            vit_tensor = self.vit_transform(pil_img)
            h, w = vit_tensor.shape[1:]
            ph, pw = h // 14, w // 14
            data['num_tokens'] += ph * pw
            data['image_tensor_list'].append(vit_tensor)
            patch_dims_cond.append((ph, pw))

            scaled = kp2d.copy()
            scaled[:, 0] *= (pw * 14) / orig_w
            scaled[:, 1] *= (ph * 14) / orig_h
            scaled_kp2d_cond.append(torch.from_numpy(scaled).float())
            kp3d_cond.append(torch.from_numpy(kp3d).float())

        # 3b+3c) N × [pose → vae_image] interleaved
        #         Each generation view: pose description immediately followed by its vae_image
        R_cond0 = self.poses[pose_indices[0]][:3, :3]
        t_cond0 = self.poses[pose_indices[0]][:3, 3]
        latent_dims_gen = []
        scaled_kp2d_gen = []
        kp3d_gen = []

        for j in range(N):
            # -- pose description --
            pose_j = self.poses[pose_indices[M + j]]
            if self.pose_encoding == 'text':
                R_rel = pose_j[:3, :3] @ R_cond0.T
                t_rel = pose_j[:3, 3] - t_cond0
                text = _pose_to_text(R_rel, t_rel)
                data = self._add_text(data, text, need_loss=False, enable_cfg=False)
            else:  # 'token'
                data['sequence_plan'].append({
                    'type': 'pose_token',
                    'loss': 0,
                    'special_token_loss': 0,
                    'special_token_label': None,
                })
                pose_flat = pose_j[:3, :].flatten().astype(np.float32)  # (12,)
                data['pose_tensor_list'].append(torch.from_numpy(pose_flat))

            # -- immediately followed by corresponding vae_image --
            pil_img, kp2d, kp3d = views[M + j]
            data['sequence_plan'].append({
                'type': 'vae_image',
                'enable_cfg': 0,
                'loss': 1,
                'special_token_loss': 0,
                'special_token_label': None,
            })
            gen_tensor = self.transform(pil_img)
            h, w = gen_tensor.shape[1:]
            lh, lw = h // 16, w // 16
            data['num_tokens'] += lh * lw
            data['image_tensor_list'].append(gen_tensor)
            latent_dims_gen.append((lh, lw))

            scaled = kp2d.copy()
            scaled[:, 0] *= lw / orig_w
            scaled[:, 1] *= lh / orig_h
            scaled_kp2d_gen.append(torch.from_numpy(scaled).float())
            kp3d_gen.append(torch.from_numpy(kp3d).float())

        # 4) smoothap_data: among M condition views (vit side)
        data['smoothap_data'] = {
            'num_views': M,
            'pts2d_list': scaled_kp2d_cond,   # list of M × (K, 2)
            'pts3d_list': kp3d_cond,           # list of M × (K, 3)
            'patch_dims': patch_dims_cond,     # list of M × (ph, pw)
        }

        # 5) gen_smoothap_data: among N generation views (vae side)
        data['gen_smoothap_data'] = {
            'num_views': N,
            'pts2d_list': scaled_kp2d_gen,     # list of N × (K, 2)
            'pts3d_list': kp3d_gen,            # list of N × (K, 3)
            'latent_dims': latent_dims_gen,    # list of N × (lh, lw)
        }

        return data

    # ------------------------------------------------------------------
    # _init_data override: add pose_tensor_list field
    # ------------------------------------------------------------------
    def _init_data(self):
        data = super()._init_data()
        data['pose_tensor_list'] = []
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
                    print(f"Error processing Objaverse cond_gen obj#{obj_index}: {e}")
                    traceback.print_exc()
                    continue

            row_start_id = 0
            print(
                f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}"
            )
