"""Tar-based image reader for Objaverse rendered datasets.

Builds a numpy offset index at init time so that reads bypass the
``tarfile`` module entirely — just ``open() + seek() + read()``.

Tar naming convention (differs from the original on-disk layout)::

    Original:  {obj_name}/color_{pose_idx:06d}.png
    In tar:    {obj_name}/{pose_idx:06d}.color.png

Usage::

    reader = TarImageReader.get_shared("/path/to/tar_dir")
    rgb_bytes = reader.read_file(obj_name, f"{pose_idx:06d}.color.png")
"""

import os
import pickle
import tarfile
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image

_TYPE_MAP = {"color": 0, "depth": 1, "mask": 2}


class TarImageReader:
    """Random-access reader for images stored across multiple tar shards.

    Index layout (all numpy)::

        _obj_hashes_sorted   S{L}[N]          sorted object hashes
        _obj_tar_idx         int16[N]          which tar each object lives in
        _offsets             int64[N, P, 3]    byte offset per (obj, pose, type)
        _sizes               int32[N, P, 3]    byte size   per (obj, pose, type)

    Use :meth:`get_shared` to reuse a single instance across datasets.
    """

    _instances = {}

    @classmethod
    def get_shared(cls, tar_dir, **kwargs):
        """Return a shared instance for *tar_dir*, creating one if needed."""
        key = os.path.abspath(tar_dir)
        if key not in cls._instances:
            cls._instances[key] = cls(tar_dir, **kwargs)
        return cls._instances[key]

    def __init__(self, tar_dir, cache_size=8, num_poses=42):
        self.tar_dir = tar_dir
        self.cache_size = cache_size
        self.num_poses = num_poses

        self._tar_paths = []
        self._obj_hashes_sorted = None  # numpy S{L}[N]
        self._obj_tar_idx = None        # numpy int16[N]
        self._offsets = None            # numpy int64[N, num_poses, 3]
        self._sizes = None              # numpy int32[N, num_poses, 3]
        self._handle_cache = OrderedDict()

        self._build_index()

    def _lookup_obj_idx(self, obj_name):
        """Binary search for *obj_name* in the sorted hash array."""
        obj_key = obj_name.split("/")[-1] if "/" in obj_name else obj_name
        key_bytes = obj_key.encode('ascii')
        idx = int(np.searchsorted(self._obj_hashes_sorted, key_bytes))
        if idx < len(self._obj_hashes_sorted) and self._obj_hashes_sorted[idx] == key_bytes:
            return idx
        return None

    def get_tar_index(self, obj_name):
        """Return the tar file index for *obj_name*, or -1 if not found."""
        idx = self._lookup_obj_idx(obj_name)
        if idx is None:
            return -1
        return int(self._obj_tar_idx[idx])

    def _build_index(self):
        """Build numpy offset index, with disk caching."""
        cache_path = os.path.join(self.tar_dir, "_tar_index_v4.pkl")
        tar_files = sorted(
            f for f in os.listdir(self.tar_dir) if f.endswith(".tar")
        )
        tar_paths = [os.path.join(self.tar_dir, f) for f in tar_files]

        if os.path.isfile(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    cached = pickle.load(f)
                if cached.get("tar_files") == tar_files:
                    self._tar_paths = tar_paths
                    obj_hashes = cached["obj_hashes"]
                    max_len = max(len(h) for h in obj_hashes)
                    self._obj_hashes_sorted = np.array(obj_hashes, dtype=f'S{max_len}')
                    self._obj_tar_idx = cached["obj_tar_idx"]
                    self._offsets = cached["offsets"]
                    self._sizes = cached["sizes"]
                    print(f"[TarImageReader] Loaded cached index: "
                          f"{len(obj_hashes)} objects from {len(tar_files)} tars.")
                    return
            except Exception:
                pass

        # Full scan
        print(f"[TarImageReader] Building index for {len(tar_files)} tar files "
              f"(first run, may take a few minutes) ...")

        self._tar_paths = tar_paths
        tar_path_to_idx = {p: i for i, p in enumerate(tar_paths)}

        # Pass 1: collect unique object hashes
        obj_to_tar_idx = {}
        for tf_name in tar_files:
            tf_path = os.path.join(self.tar_dir, tf_name)
            tf_idx = tar_path_to_idx[tf_path]
            with tarfile.open(tf_path, "r") as tf:
                for name in tf.getnames():
                    obj_hash = name.split("/")[0]
                    if obj_hash not in obj_to_tar_idx:
                        obj_to_tar_idx[obj_hash] = tf_idx

        obj_hashes = sorted(obj_to_tar_idx.keys())
        obj_hash_to_idx = {h: i for i, h in enumerate(obj_hashes)}
        N = len(obj_hashes)

        max_len = max(len(h) for h in obj_hashes)
        self._obj_hashes_sorted = np.array(obj_hashes, dtype=f'S{max_len}')
        self._obj_tar_idx = np.array(
            [obj_to_tar_idx[h] for h in obj_hashes], dtype=np.int16
        )
        self._offsets = np.zeros((N, self.num_poses, 3), dtype=np.int64)
        self._sizes = np.zeros((N, self.num_poses, 3), dtype=np.int32)

        # Pass 2: fill offset arrays
        for tf_name in tar_files:
            tf_path = os.path.join(self.tar_dir, tf_name)
            with tarfile.open(tf_path, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    parts = member.name.split("/")
                    if len(parts) != 2:
                        continue
                    obj_hash = parts[0]
                    fname_parts = parts[1].split(".")
                    if len(fname_parts) != 3 or fname_parts[2] != "png":
                        continue
                    type_idx = _TYPE_MAP.get(fname_parts[1])
                    if type_idx is None:
                        continue
                    try:
                        pose_idx = int(fname_parts[0])
                    except ValueError:
                        continue
                    if pose_idx >= self.num_poses:
                        continue
                    idx = obj_hash_to_idx.get(obj_hash)
                    if idx is None:
                        continue
                    self._offsets[idx, pose_idx, type_idx] = member.offset_data
                    self._sizes[idx, pose_idx, type_idx] = member.size

        print(f"[TarImageReader] Indexed {N} objects "
              f"({N * self.num_poses * 3} file slots).")

        try:
            with open(cache_path, "wb") as f:
                pickle.dump({
                    "tar_files": tar_files,
                    "obj_hashes": obj_hashes,
                    "obj_tar_idx": self._obj_tar_idx,
                    "offsets": self._offsets,
                    "sizes": self._sizes,
                }, f, protocol=pickle.HIGHEST_PROTOCOL)
            size_mb = os.path.getsize(cache_path) / 1024 / 1024
            print(f"[TarImageReader] Index cached to {cache_path} ({size_mb:.0f} MB)")
        except Exception as e:
            print(f"[TarImageReader] Warning: failed to cache index: {e}")

    def _get_file_handle(self, tar_path):
        """Return (possibly cached) raw file handle for *tar_path*."""
        if tar_path in self._handle_cache:
            self._handle_cache.move_to_end(tar_path)
            return self._handle_cache[tar_path]
        if len(self._handle_cache) >= self.cache_size:
            _, old_fh = self._handle_cache.popitem(last=False)
            old_fh.close()
        fh = open(tar_path, "rb")
        self._handle_cache[tar_path] = fh
        return fh

    def read_file(self, obj_name, filename):
        """Read raw bytes of *filename* for *obj_name*. Returns None if missing."""
        obj_idx = self._lookup_obj_idx(obj_name)
        if obj_idx is None:
            return None
        fname_parts = filename.split(".")
        try:
            pose_idx = int(fname_parts[0])
            type_idx = _TYPE_MAP[fname_parts[1]]
        except (ValueError, KeyError, IndexError):
            return None
        size = int(self._sizes[obj_idx, pose_idx, type_idx])
        if size == 0:
            return None
        offset = int(self._offsets[obj_idx, pose_idx, type_idx])
        tar_path = self._tar_paths[self._obj_tar_idx[obj_idx]]
        fh = self._get_file_handle(tar_path)
        fh.seek(offset)
        return fh.read(size)

    def has_object(self, obj_name):
        """Check whether *obj_name* exists in the index."""
        return self._lookup_obj_idx(obj_name) is not None

    def close(self):
        """Close all cached file handles."""
        for fh in self._handle_cache.values():
            fh.close()
        self._handle_cache.clear()


def load_view_from_tar(reader, obj_name, pose_idx, poses, intrinsic, num_keypoints, rng=None):
    """Load one view (color + depth + mask) from tar, return (PIL, kp2d, kp3d).

    Mirrors ``_load_view`` in the dataset classes but reads from tar.
    Returns ``None`` on any failure.
    """
    from .objaverse_corr_dataset import _img_coord_2_obj_coord

    prefix = f"{pose_idx:06d}"
    rgb_bytes = reader.read_file(obj_name, f"{prefix}.color.png")
    depth_bytes = reader.read_file(obj_name, f"{prefix}.depth.png")
    mask_bytes = reader.read_file(obj_name, f"{prefix}.mask.png")

    if rgb_bytes is None or depth_bytes is None or mask_bytes is None:
        return None

    rgb = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_COLOR)
    if rgb is None:
        return None
    rgb = rgb[..., ::-1].copy()

    depth = cv2.imdecode(np.frombuffer(depth_bytes, np.uint8), cv2.IMREAD_ANYDEPTH)
    if depth is None:
        return None
    depth = depth / 1000.0

    mask = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None

    keypoints2d = np.stack(np.where(mask > 0), -1)[:, ::-1]
    if len(keypoints2d) == 0:
        return None
    replace = len(keypoints2d) < num_keypoints
    if rng is None:
        chosen = np.random.choice(len(keypoints2d), num_keypoints, replace=replace)
    else:
        chosen = rng.choice(len(keypoints2d), num_keypoints, replace=replace)
    keypoints2d = keypoints2d[chosen].astype(np.float32)

    pose = poses[pose_idx]
    keypoints3d = _img_coord_2_obj_coord(keypoints2d, depth, intrinsic, pose)

    pil_image = Image.fromarray(rgb)
    return pil_image, keypoints2d, keypoints3d.astype(np.float32)
