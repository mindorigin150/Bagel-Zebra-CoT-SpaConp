"""Random-access reader for CO3D images stored in per-category tar files.

Follows the same optimization patterns as TarImageReader (objaverse):
- Pickle-cached index for instant subsequent loads
- Raw ``open() + seek() + read()`` bypassing the tarfile module
- LRU file-handle cache (OrderedDict)
- Singleton via ``get_shared()``

Usage::

    reader = CO3DTarReader.get_shared("/path/to/tar_images_v5")
    pil_img = reader.open_image("apple/12_104_640/images/frame000003.jpg")
    raw = reader.read_bytes("apple/12_104_640/camera_poses.npz")
"""

import io
import os
import pickle
import tarfile
from collections import OrderedDict

from PIL import Image


class CO3DTarReader:
    """Random-access reader for CO3D data packed into per-category tars."""

    _instances = {}

    @classmethod
    def get_shared(cls, tar_dir, **kwargs):
        """Return a shared instance for *tar_dir*, creating one if needed."""
        key = os.path.abspath(tar_dir)
        if key not in cls._instances:
            cls._instances[key] = cls(tar_dir, **kwargs)
        return cls._instances[key]

    def __init__(self, tar_dir, cache_size=8):
        """
        Args:
            tar_dir: Directory containing ``{category}.tar`` files.
            cache_size: Max number of open file handles to keep in LRU cache.
        """
        self.tar_dir = tar_dir
        self.cache_size = cache_size

        self._tar_paths = []   # list[str]  – ordered tar file paths
        self._index = {}       # {member_path: (tar_idx, offset, size)}
        self._dir_cache = {}   # {dir_path: [child_names]}
        self._handle_cache = OrderedDict()  # tar_path -> file handle

        self._build_index()

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _build_index(self):
        """Build or load the member index with disk caching."""
        cache_path = os.path.join(self.tar_dir, "_co3d_tar_index.pkl")
        tar_files = sorted(
            f for f in os.listdir(self.tar_dir) if f.endswith(".tar")
        )
        tar_paths = [os.path.join(self.tar_dir, f) for f in tar_files]

        # Try loading cached index
        if os.path.isfile(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    cached = pickle.load(f)
                if cached.get("tar_files") == tar_files:
                    self._tar_paths = tar_paths
                    self._index = cached["index"]
                    print(
                        f"[CO3DTarReader] Loaded cached index: "
                        f"{len(self._index)} members from {len(tar_files)} tars."
                    )
                    return
            except Exception:
                pass

        # Full scan
        print(
            f"[CO3DTarReader] Building index for {len(tar_files)} tar files "
            f"(first run, may take a few minutes) ..."
        )

        self._tar_paths = tar_paths
        index = {}

        for tar_idx, tf_path in enumerate(tar_paths):
            with tarfile.open(tf_path, "r:") as tf:
                for member in tf.getmembers():
                    if member.isfile():
                        index[member.name] = (tar_idx, member.offset_data, member.size)

        self._index = index

        # Persist cache
        try:
            with open(cache_path, "wb") as f:
                pickle.dump(
                    {"tar_files": tar_files, "index": index},
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            size_mb = os.path.getsize(cache_path) / 1024 / 1024
            print(f"[CO3DTarReader] Index cached to {cache_path} ({size_mb:.1f} MB)")
        except Exception as e:
            print(f"[CO3DTarReader] Warning: failed to cache index: {e}")

        print(f"[CO3DTarReader] Indexed {len(index)} members from {len(tar_files)} tars.")

    # ------------------------------------------------------------------
    # File handle management
    # ------------------------------------------------------------------

    def _get_file_handle(self, tar_path):
        """Return a (possibly cached) raw file handle for *tar_path*."""
        if tar_path in self._handle_cache:
            self._handle_cache.move_to_end(tar_path)
            return self._handle_cache[tar_path]
        if len(self._handle_cache) >= self.cache_size:
            _, old_fh = self._handle_cache.popitem(last=False)
            old_fh.close()
        fh = open(tar_path, "rb")
        self._handle_cache[tar_path] = fh
        return fh

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def read_bytes(self, member_path):
        """Read raw bytes for *member_path*. Returns ``None`` if not found."""
        entry = self._index.get(member_path)
        if entry is None:
            return None
        tar_idx, offset, size = entry
        fh = self._get_file_handle(self._tar_paths[tar_idx])
        fh.seek(offset)
        return fh.read(size)

    def open_image(self, member_path):
        """Read and return a PIL Image for *member_path*. Returns ``None`` if not found."""
        data = self.read_bytes(member_path)
        if data is None:
            return None
        return Image.open(io.BytesIO(data)).convert("RGB")

    def exists(self, member_path):
        """Check whether *member_path* exists in the index."""
        return member_path in self._index

    def list_dir(self, dir_path):
        """List immediate children under a virtual directory path.

        Returns sorted list of child names (not full paths).
        """
        if dir_path in self._dir_cache:
            return self._dir_cache[dir_path]

        prefix = dir_path.rstrip("/") + "/"
        children = set()
        for key in self._index:
            if key.startswith(prefix):
                remainder = key[len(prefix):]
                child = remainder.split("/")[0]
                children.add(child)

        result = sorted(children)
        self._dir_cache[dir_path] = result
        return result

    def has_category(self, category):
        """Check whether a tar for *category* exists."""
        tar_path = os.path.join(self.tar_dir, f"{category}.tar")
        return os.path.isfile(tar_path)

    def close(self):
        """Close all cached file handles."""
        for fh in self._handle_cache.values():
            fh.close()
        self._handle_cache.clear()
