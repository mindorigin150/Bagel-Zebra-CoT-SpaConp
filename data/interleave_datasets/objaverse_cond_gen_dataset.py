"""Objaverse conditional multi-view generation dataset (Experiment B).

Input: M condition views (vit_image, loss=0) + target camera poses
Output: N generated views (vae_image, loss=1 with MSE)

- M condition views → ViT → refine_conv → smoothap_data (among M views)
- N generated views → denoised VAE latent ``hat_z0`` → gen_refine_conv → gen_smoothap_data (among N views)
- Camera poses described via natural-language text (no model change needed)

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


def _pose_to_spherical(pose):
    """Convert a 4×4 obj2cam pose to spherical coordinates.

    Uses Blender/Objaverse convention: Z-up, -Y forward (front of object).
    azimuth=0° when viewing the front, +90° is the right side.

    Returns:
        (azimuth_deg, elevation_deg, distance)
    """
    cam_pos = np.linalg.inv(pose)[:3, 3]
    dist = np.linalg.norm(cam_pos)
    elevation = np.rad2deg(np.arcsin(np.clip(cam_pos[2] / dist, -1, 1)))
    azimuth = np.rad2deg(np.arctan2(cam_pos[0], -cam_pos[1]))
    return azimuth, elevation, dist


def _normalize_angle(deg):
    """Normalize angle to [-180, 180]."""
    return (deg + 180) % 360 - 180


def _image_axes(pose):
    """Return (right, up, forward) unit vectors of the rendered image in object space.

    Accounts for the Blender coordinate change ``["X", "-Y", "-Z"]``:
    image right = camera X, image up = -camera Y (Y is flipped).
    """
    R = pose[:3, :3]
    img_right = R.T @ np.array([1.0, 0.0, 0.0])
    img_up = -(R.T @ np.array([0.0, 1.0, 0.0]))
    img_fwd = R.T @ np.array([0.0, 0.0, 1.0])
    return img_right, img_up, img_fwd


def _viewer_local_decompose(pose_ref, pose_tgt):
    """Decompose relative pose change into viewer-local (right, up, roll).

    All values are in degrees.  Positive *right* = rightward in the reference
    image, positive *up* = upward in the reference image, positive *roll* =
    clockwise tilt from reference to target.
    """
    pos_ref = np.linalg.inv(pose_ref)[:3, 3]
    pos_tgt = np.linalg.inv(pose_tgt)[:3, 3]
    dist = np.linalg.norm(pos_ref)

    ref_dir = pos_ref / dist
    tgt_dir = pos_tgt / dist

    img_right, img_up, _ = _image_axes(pose_ref)

    # --- orbital motion (great-circle arc projected onto image axes) ---
    cos_a = np.clip(np.dot(ref_dir, tgt_dir), -1.0, 1.0)
    arc = np.rad2deg(np.arccos(cos_a))

    tang = tgt_dir - np.dot(tgt_dir, ref_dir) * ref_dir
    tn = np.linalg.norm(tang)
    if tn > 1e-6 and arc > 0.5:
        tang /= tn
        lr = np.dot(tang, img_right) * arc
        ud = np.dot(tang, img_up) * arc
    else:
        lr, ud = 0.0, 0.0

    # --- roll change (rotation of image vertical) ---
    _, tgt_up, tgt_fwd = _image_axes(pose_tgt)
    # Project both ups onto the target viewing plane for a clean comparison
    ref_up_proj = img_up - np.dot(img_up, tgt_fwd) * tgt_fwd
    tgt_up_proj = tgt_up - np.dot(tgt_up, tgt_fwd) * tgt_fwd
    n1, n2 = np.linalg.norm(ref_up_proj), np.linalg.norm(tgt_up_proj)
    if n1 > 1e-6 and n2 > 1e-6:
        cos_r = np.clip(np.dot(ref_up_proj / n1, tgt_up_proj / n2), -1.0, 1.0)
        d_roll = np.rad2deg(np.arccos(cos_r))
        if np.dot(np.cross(ref_up_proj, tgt_up_proj), tgt_fwd) < 0:
            d_roll = -d_roll
    else:
        d_roll = 0.0

    return lr, ud, d_roll


def _elevation_label(el_deg):
    """Map elevation to a coarse semantic label."""
    if el_deg > 60:
        return "from nearly the top"
    if el_deg > 30:
        return "from a high angle"
    if el_deg > 10:
        return "from slightly above"
    if el_deg > -10:
        return "at roughly eye level"
    if el_deg > -30:
        return "from slightly below"
    if el_deg > -60:
        return "from a low angle"
    return "from nearly the bottom"


def _horizontal_label(delta_az, ref_label="the reference"):
    """Map relative azimuth delta to a directional label."""
    a = abs(delta_az)
    side = "to the right" if delta_az >= 0 else "to the left"
    if a < 15:
        return f"from a similar horizontal angle as {ref_label}"
    if a < 60:
        return f"slightly {side} around the object from {ref_label}"
    if a < 120:
        return f"{side} around the object from {ref_label}"
    if a < 165:
        return f"far {side} around the object from {ref_label}"
    return f"from the opposite side of the object from {ref_label}"


def _pose_to_natural_text(pose_ref, pose_tgt, ref_label="the reference view"):
    """Convert reference and target 4×4 poses to a natural language description.

    Uses viewer-local decomposition: "left/right" and "up/down" always match
    the visual directions in the reference image, regardless of camera roll.
    Also describes roll (image tilt) change when significant.

    Args:
        pose_ref: 4×4 obj2cam pose of the reference view.
        pose_tgt: 4×4 obj2cam pose of the target view.
        ref_label: How the reference is named in text, e.g.
            "the reference view", "reference view 2", "the previous view".
    """
    # Absolute position of target (for coarse semantic context)
    az_tgt, el_tgt, _ = _pose_to_spherical(pose_tgt)
    az_ref, el_ref, _ = _pose_to_spherical(pose_ref)
    el_label = _elevation_label(el_tgt)
    h_label = _horizontal_label(_normalize_angle(az_tgt - az_ref), ref_label)

    # Viewer-local relative change (in image-space directions)
    lr, ud, d_roll = _viewer_local_decompose(pose_ref, pose_tgt)

    # Round to 5° for readability
    lr_r = round(abs(lr) / 5) * 5
    ud_r = round(abs(ud) / 5) * 5
    roll_r = round(abs(d_roll) / 5) * 5

    parts = []
    if lr_r >= 10:
        parts.append(f"about {lr_r}\u00b0 {'to the right' if lr >= 0 else 'to the left'}")
    if ud_r >= 10:
        parts.append(f"about {ud_r}\u00b0 {'upward' if ud >= 0 else 'downward'}")

    desc = f"Based on {ref_label}, generate a novel view of the object {el_label}, {h_label}."
    if parts:
        desc += f" The camera orbits around the object {' and '.join(parts)} from {ref_label}."
    if roll_r >= 10:
        direction = "clockwise" if d_roll >= 0 else "counterclockwise"
        desc += f" The view tilts about {roll_r}\u00b0 {direction}."

    return desc


def _sort_by_proximity(poses, indices):
    """Greedy nearest-neighbor ordering for chain mode.

    Starts from the first index, repeatedly picks the closest remaining pose.
    """
    remaining = list(indices)
    ordered = [remaining.pop(0)]
    while remaining:
        last_pos = np.linalg.inv(poses[ordered[-1]])[:3, 3]
        dists = [np.linalg.norm(np.linalg.inv(poses[r])[:3, 3] - last_pos)
                 for r in remaining]
        nearest = remaining.pop(int(np.argmin(dists)))
        ordered.append(nearest)
    return ordered


class ObjaverseCondGenIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):
    """Iterable dataset for conditional multi-view generation training.

    Produces M ``vit_image`` entries (condition views, loss=0) followed by
    N pose descriptions and N ``vae_image`` entries (generation targets, loss=1).

    Camera poses are injected as natural-language text descriptions via
    ``_pose_to_natural_text``.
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
        max_cond_views=None,
        max_gen_views=None,
        chain_prob=0.5,
        num_keypoints=3000,
        local_rank=0,
        world_size=1,
        num_workers=8,
        data_status=None,
        poses_path="data/obj_poses.npy",
        obj_list_path="data/10k.txt",
        pose_sampling="reject",
        tar_dir=None,
        debug_fixed_sample=False,
        debug_fixed_object_index=0,
        debug_fixed_cond_pose_indices=None,
        debug_fixed_gen_pose_indices=None,
        debug_fixed_ref_index=0,
        debug_fixed_keypoint_seed=0,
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
        self.max_cond_views = max_cond_views or num_cond_views
        self.max_gen_views = max_gen_views or num_gen_views
        self.randomize_mn = (max_cond_views is not None or max_gen_views is not None)
        self.chain_prob = chain_prob
        self.num_keypoints = num_keypoints
        self.pose_sampling = pose_sampling
        self.debug_fixed_sample = debug_fixed_sample
        self.debug_fixed_object_index = int(debug_fixed_object_index)
        self.debug_fixed_cond_pose_indices = (
            [int(idx) for idx in debug_fixed_cond_pose_indices]
            if debug_fixed_cond_pose_indices is not None else None
        )
        self.debug_fixed_gen_pose_indices = (
            [int(idx) for idx in debug_fixed_gen_pose_indices]
            if debug_fixed_gen_pose_indices is not None else None
        )
        self.debug_fixed_ref_index = int(debug_fixed_ref_index)
        self.debug_fixed_keypoint_seed = int(debug_fixed_keypoint_seed)
        print(f"[ObjaverseCondGen] "
              f"num_cond_views={num_cond_views}, num_gen_views={num_gen_views}, "
              f"max_cond_views={self.max_cond_views}, max_gen_views={self.max_gen_views}, "
              f"randomize_mn={self.randomize_mn}, chain_prob={self.chain_prob}, "
              f"pose_sampling={self.pose_sampling!r}")
        if self.debug_fixed_sample:
            print(f"[ObjaverseCondGen] fixed_eval enabled: "
                  f"object_index={self.debug_fixed_object_index}, "
                  f"cond_pose_indices={self.debug_fixed_cond_pose_indices}, "
                  f"gen_pose_indices={self.debug_fixed_gen_pose_indices}, "
                  f"ref_index={self.debug_fixed_ref_index}, "
                  f"keypoint_seed={self.debug_fixed_keypoint_seed}")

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

        # Tar-based reading (optional, shared instance to avoid COW duplication)
        self.tar_reader = None
        if tar_dir is not None:
            from .objaverse_tar_reader import TarImageReader
            self.tar_reader = TarImageReader.get_shared(tar_dir)

        self.data_paths = list(range(len(self.obj_names)))
        self.set_epoch()

    # ------------------------------------------------------------------
    # Core: load one view
    # ------------------------------------------------------------------
    def _make_view_rng(self, pose_idx):
        """Return a deterministic RNG for one pose in fixed-sample mode."""
        if not self.debug_fixed_sample:
            return None
        return np.random.RandomState(self.debug_fixed_keypoint_seed + int(pose_idx))

    def _sample_keypoints(self, keypoints2d, rng):
        """Sample 2-D foreground points, optionally with a deterministic RNG."""
        replace = len(keypoints2d) < self.num_keypoints
        if rng is None:
            chosen = np.random.choice(len(keypoints2d), self.num_keypoints, replace=replace)
        else:
            chosen = rng.choice(len(keypoints2d), self.num_keypoints, replace=replace)
        return keypoints2d[chosen].astype(np.float32)

    def _get_fixed_pose_indices(self):
        """Return deterministic condition / generation pose indices for fixed eval."""
        cond_pose_indices = self.debug_fixed_cond_pose_indices
        gen_pose_indices = self.debug_fixed_gen_pose_indices

        if cond_pose_indices is None:
            cond_pose_indices = list(range(self.num_cond_views))
        if gen_pose_indices is None:
            gen_pose_indices = list(range(self.num_cond_views, self.num_cond_views + self.num_gen_views))

        if len(cond_pose_indices) != self.num_cond_views:
            raise ValueError(
                f"debug_fixed_cond_pose_indices expects {self.num_cond_views} entries, "
                f"got {len(cond_pose_indices)}"
            )
        if len(gen_pose_indices) != self.num_gen_views:
            raise ValueError(
                f"debug_fixed_gen_pose_indices expects {self.num_gen_views} entries, "
                f"got {len(gen_pose_indices)}"
            )

        pose_indices = [*cond_pose_indices, *gen_pose_indices]
        if len(set(pose_indices)) != len(pose_indices):
            raise ValueError(f"Fixed pose indices must be unique, got {pose_indices}")
        if min(pose_indices) < 0 or max(pose_indices) >= self.poses.shape[0]:
            raise ValueError(f"Fixed pose indices out of range: {pose_indices}")
        if not (0 <= self.debug_fixed_ref_index < self.num_cond_views):
            raise ValueError(
                f"debug_fixed_ref_index must be in [0, {self.num_cond_views - 1}], "
                f"got {self.debug_fixed_ref_index}"
            )
        return np.array(pose_indices, dtype=np.int64)

    def _load_view(self, obj_name, pose_idx, rng=None):
        """Return (PIL image, kp2d, kp3d) for one view, or None on failure."""
        if self.tar_reader is not None:
            from .objaverse_tar_reader import load_view_from_tar
            return load_view_from_tar(
                self.tar_reader, obj_name, pose_idx,
                self.poses, self.intrinsic, self.num_keypoints, rng=rng,
            )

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
        keypoints2d = self._sample_keypoints(keypoints2d, rng=rng)

        pose = self.poses[pose_idx]
        keypoints3d = _img_coord_2_obj_coord(keypoints2d, depth, self.intrinsic, pose)

        pil_image = Image.fromarray(rgb)
        return pil_image, keypoints2d, keypoints3d.astype(np.float32)

    # ------------------------------------------------------------------
    # parse_row: produce one sample dict
    # ------------------------------------------------------------------
    def parse_row(self, obj_index):
        """Build a sample with M condition views and N generation target views.

        Supports two interaction modes selected per sample:
        - **ref**: each gen view explicitly references a cond view by label.
        - **chain**: gen₀ references a cond view; subsequent gens reference
          the previous gen view (sorted by proximity for small steps).

        When ``max_cond_views`` / ``max_gen_views`` are set, M and N are
        sampled uniformly at random each call.
        """
        # --- 1) Determine M, N, mode ---
        if self.debug_fixed_sample:
            M = self.num_cond_views
            N = self.num_gen_views
        elif self.randomize_mn:
            M = np.random.randint(1, self.max_cond_views + 1)
            N = np.random.randint(1, self.max_gen_views + 1)
        else:
            M = self.num_cond_views
            N = self.num_gen_views
        Total = M + N

        if self.debug_fixed_sample:
            mode = "ref"
        elif M == 1 and N > 1 and np.random.random() < self.chain_prob:
            mode = "chain"
        else:
            mode = "ref"

        if self.debug_fixed_sample:
            obj_index = self.debug_fixed_object_index
        obj_name = self.obj_names[obj_index]
        num_poses = self.poses.shape[0]

        if num_poses < Total:
            return {}

        # --- 2) Select M+N non-overlapping poses; all pairwise angles ≤ 120° ---
        if self.debug_fixed_sample:
            pose_indices = self._get_fixed_pose_indices()
        elif self.pose_sampling == "greedy":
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

        # Build a map from pose index → position in views list
        pose_idx_list = list(pose_indices)

        # --- 3) Load all M+N views ---
        views = []
        for idx in pose_indices:
            v = self._load_view(obj_name, idx, rng=self._make_view_rng(idx))
            if v is None:
                return {}
            views.append(v)  # (PIL, kp2d[K,2], kp3d[K,3])

        data = self._init_data()
        orig_h, orig_w = 512, 512

        # --- 4) Task text (CFG-enabled) ---
        data = self._add_text(
            data,
            "Generate novel views of the object from specified viewpoints.",
            need_loss=False, enable_cfg=True,
        )

        # --- 5) M condition views with labels ---
        patch_dims_cond = []
        scaled_kp2d_cond = []
        kp3d_cond = []

        for i in range(M):
            # Text label before each cond view
            label = "Reference view:" if M == 1 else f"Reference view {i + 1}:"
            data = self._add_text(data, label, need_loss=False, enable_cfg=False)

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

        # --- 6) N generation views (pose + vae_image interleaved) ---
        gen_pose_indices = [int(pose_indices[M + j]) for j in range(N)]
        if mode == "chain":
            gen_pose_indices = _sort_by_proximity(self.poses, gen_pose_indices)

        latent_dims_gen = []
        scaled_kp2d_gen = []
        kp3d_gen = []

        for j, gen_pidx in enumerate(gen_pose_indices):
            pose_j = self.poses[gen_pidx]

            # -- pose description (natural language) --
            if mode == "chain":
                if j == 0:
                    ref_pose = self.poses[pose_indices[0]]
                    ref_label = "the reference view"
                else:
                    ref_pose = self.poses[gen_pose_indices[j - 1]]
                    ref_label = "the previous view"
            else:  # ref mode
                if self.debug_fixed_sample:
                    ref_k = self.debug_fixed_ref_index
                else:
                    ref_k = np.random.randint(M)
                ref_pose = self.poses[pose_indices[ref_k]]
                ref_label = ("the reference view" if M == 1
                             else f"reference view {ref_k + 1}")

            text = _pose_to_natural_text(ref_pose, pose_j, ref_label)
            data = self._add_text(data, text, need_loss=False, enable_cfg=False)

            # -- vae_image (look up correct view by pose index) --
            view_pos = pose_idx_list.index(gen_pidx)
            pil_img, kp2d, kp3d = views[view_pos]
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

        # --- 7) SmoothAP data ---
        data['smoothap_data'] = {
            'num_views': M,
            'pts2d_list': scaled_kp2d_cond,
            'pts3d_list': kp3d_cond,
            'patch_dims': patch_dims_cond,
        }
        data['gen_smoothap_data'] = {
            'num_views': N,
            'pts2d_list': scaled_kp2d_gen,
            'pts3d_list': kp3d_gen,
            'latent_dims': latent_dims_gen,
        }

        return data

    # ------------------------------------------------------------------
    # Iterator
    # ------------------------------------------------------------------
    def __iter__(self):
        if self.debug_fixed_sample:
            data_paths_per_worker = [self.debug_fixed_object_index]
            worker_id = 0
        else:
            data_paths_per_worker, worker_id = self.get_data_paths_per_worker()

        # Sort objects by tar file for sequential I/O (fewer file handle misses)
        if self.tar_reader is not None:
            data_paths_per_worker = sorted(
                data_paths_per_worker,
                key=lambda idx: self.tar_reader.get_tar_index(self.obj_names[idx]),
            )

        if self.debug_fixed_sample:
            row_start_id = 0
        elif self.data_status is not None:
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
            # print(
            #     f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}"
            # )
