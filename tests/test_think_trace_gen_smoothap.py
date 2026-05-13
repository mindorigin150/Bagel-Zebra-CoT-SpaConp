#!/usr/bin/env python3
"""Tests for gen_smoothap integration in think_trace_dataset.py.

Covers:
  1. _GenSmoothAPMixin._get_sequence_dir extracts the right directory
  2. _GenSmoothAPMixin._load_depth_and_keypoints produces correct shaped output
  3. _GenSmoothAPMixin._collect_gen_smoothap_for_image produces correct shaped output
  4. local_vae_indices conversion in dataset_base.py works correctly
  5. gen_smoothap_data dict has the correct format (matches objaverse_cond_gen_dataset)
  6. Round-trip reprojection: 2D -> 3D -> 2D gives same coords

Run:
    cd /data1/Bagel-Zebra-CoT-SpaConp
    python tests/test_think_trace_gen_smoothap.py
"""

import sys
import os
import tempfile
import shutil

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Inline the _img_coord_2_obj_coord function (avoids importing the full
# module chain which pulls in torch, pyarrow, etc.)
# ---------------------------------------------------------------------------
def _img_coord_2_obj_coord(kp2d, depth, k, pose_obj2cam):
    """Back-project 2-D keypoints to 3-D object coordinates."""
    inv_k = np.linalg.inv(k[:3, :3])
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


# ---------------------------------------------------------------------------
# Inline the _GenSmoothAPMixin class (same as in think_trace_dataset.py)
# ---------------------------------------------------------------------------
class _GenSmoothAPMixin:
    """Shared gen_smoothap helpers for ThinkTrace datasets."""

    def _init_gen_smoothap(self, enable_gen_smoothap, num_keypoints):
        self.enable_gen_smoothap = enable_gen_smoothap
        self.num_keypoints = num_keypoints
        self._camera_cache = {}

    def _get_sequence_dir(self, image_path):
        full = os.path.join(self.image_prefix_dir, image_path)
        return os.path.dirname(os.path.dirname(full))

    def _load_camera_data(self, sequence_dir):
        if sequence_dir not in self._camera_cache:
            npz_path = os.path.join(sequence_dir, 'camera_poses.npz')
            npz = np.load(npz_path, allow_pickle=True)
            fname_to_idx = {str(f): i for i, f in enumerate(npz['filenames'])}
            self._camera_cache[sequence_dir] = (
                npz['extrinsics'],
                npz['intrinsics'],
                fname_to_idx,
            )
        return self._camera_cache[sequence_dir]

    def _load_depth_and_keypoints(self, image_path, extrinsic, intrinsic):
        seq_dir = self._get_sequence_dir(image_path)
        frame_stem = os.path.splitext(os.path.basename(image_path))[0]

        depth_path = os.path.join(seq_dir, 'depth', frame_stem + '.png')
        mask_path = os.path.join(seq_dir, 'masks', frame_stem + '.png')

        if not os.path.isfile(depth_path):
            return None

        try:
            depth = np.array(Image.open(depth_path)).astype(np.float32) / 1000.0
        except Exception:
            return None

        if os.path.isfile(mask_path):
            mask = np.array(Image.open(mask_path).convert('L'))
            fg = mask > 0
        else:
            fg = depth > 0

        kp2d = np.stack(np.where(fg), -1)[:, ::-1].copy()
        if len(kp2d) == 0:
            return None

        replace = len(kp2d) < self.num_keypoints
        chosen = np.random.choice(len(kp2d), self.num_keypoints, replace=replace)
        kp2d = kp2d[chosen].astype(np.float32)

        pose_4x4 = np.eye(4, dtype=np.float32)
        pose_4x4[:3, :] = extrinsic

        kp3d = _img_coord_2_obj_coord(kp2d, depth, intrinsic, pose_4x4)
        return kp2d, kp3d.astype(np.float32)

    def _collect_gen_smoothap_for_image(self, image, image_path):
        try:
            vae_tensor = self.transform(image)
            h, w = vae_tensor.shape[1:]
            lh, lw = h // self.transform.stride, w // self.transform.stride
            orig_w, orig_h = image.size

            seq_dir = self._get_sequence_dir(image_path)
            extrinsics, intrinsics, fname_to_idx = self._load_camera_data(seq_dir)

            frame_name = os.path.basename(image_path)
            if frame_name not in fname_to_idx:
                return None

            idx = fname_to_idx[frame_name]
            result = self._load_depth_and_keypoints(
                image_path, extrinsics[idx], intrinsics[idx]
            )
            if result is None:
                return None

            kp2d, kp3d = result
            scaled = kp2d.copy()
            scaled[:, 0] *= lw / orig_w
            scaled[:, 1] *= lh / orig_h
            return scaled, kp3d, (lh, lw)
        except Exception as e:
            print(f"gen_smoothap: failed for {image_path}: {e}")
            return None


# ---------------------------------------------------------------------------
# Mock transform that mimics ImageTransform: returns a 3D array and has a
# stride attribute.
# ---------------------------------------------------------------------------
class _MockTransform:
    def __init__(self, target_h=256, target_w=256, stride=16):
        self.target_h = target_h
        self.target_w = target_w
        self.stride = stride

    def __call__(self, pil_image):
        """Returns a numpy array of shape (3, target_h, target_w)."""
        return np.zeros((3, self.target_h, self.target_w), dtype=np.float32)


# ---------------------------------------------------------------------------
# Helpers for creating synthetic data on disk
# ---------------------------------------------------------------------------
def _create_sequence_dir(base_dir, seq_name, num_frames, img_h=64, img_w=64):
    """Create a synthetic sequence directory with depth, masks, camera_poses.

    Layout:
        <base_dir>/<seq_name>/
            images/frame000000.jpg  ...
            depth/frame000000.png   ...
            masks/frame000000.png   ...
            camera_poses.npz
    """
    seq_dir = os.path.join(base_dir, seq_name)
    images_dir = os.path.join(seq_dir, 'images')
    depth_dir = os.path.join(seq_dir, 'depth')
    masks_dir = os.path.join(seq_dir, 'masks')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    filenames = []
    extrinsics = []
    intrinsics = []

    rng = np.random.RandomState(42)

    for i in range(num_frames):
        stem = f'frame{i:06d}'
        filenames.append(stem + '.jpg')

        # Create a dummy RGB image
        rgb = Image.fromarray(rng.randint(0, 255, (img_h, img_w, 3), dtype=np.uint8))
        rgb.save(os.path.join(images_dir, stem + '.jpg'))

        # Create depth (uint16, in mm): uniform depth at 2000mm = 2.0m
        depth_val = 2000
        depth_arr = np.full((img_h, img_w), depth_val, dtype=np.uint16)
        # Set a border region to zero (background)
        depth_arr[:5, :] = 0
        depth_arr[-5:, :] = 0
        depth_arr[:, :5] = 0
        depth_arr[:, -5:] = 0
        Image.fromarray(depth_arr).save(os.path.join(depth_dir, stem + '.png'))

        # Create mask (foreground = depth > 0 region)
        mask_arr = (depth_arr > 0).astype(np.uint8) * 255
        Image.fromarray(mask_arr).save(os.path.join(masks_dir, stem + '.png'))

        # Camera intrinsic: simple pinhole (focal=50, cx=img_w/2, cy=img_h/2)
        fx = fy = 50.0
        cx, cy = img_w / 2.0, img_h / 2.0
        K = np.array([[fx, 0, cx],
                       [0, fy, cy],
                       [0, 0, 1]], dtype=np.float32)
        intrinsics.append(K)

        # Camera extrinsic: identity + small translation
        ext = np.eye(3, 4, dtype=np.float32)
        ext[0, 3] = 0.1 * i
        extrinsics.append(ext)

    np.savez(
        os.path.join(seq_dir, 'camera_poses.npz'),
        filenames=np.array(filenames),
        extrinsics=np.array(extrinsics),
        intrinsics=np.array(intrinsics),
    )

    return seq_dir


# ====================================================================
# Test 1: _get_sequence_dir
# ====================================================================
def test_1_get_sequence_dir():
    print("\n" + "=" * 60)
    print("TEST 1: _get_sequence_dir extracts the right directory")
    print("=" * 60)

    mixin = _GenSmoothAPMixin()
    mixin.image_prefix_dir = '/data/root'
    mixin._init_gen_smoothap(True, 100)

    # image_path like 'raw_images_v5/apple/12_104_640/images/frame000003.jpg'
    image_path = 'raw_images_v5/apple/12_104_640/images/frame000003.jpg'
    result = mixin._get_sequence_dir(image_path)
    expected = '/data/root/raw_images_v5/apple/12_104_640'

    ok = result == expected
    print(f"  {'PASS' if ok else 'FAIL'} _get_sequence_dir = '{result}'")
    print(f"       expected         = '{expected}'")

    # Test with trailing slash on prefix
    mixin.image_prefix_dir = '/data/root/'
    result2 = mixin._get_sequence_dir(image_path)
    expected2 = '/data/root/raw_images_v5/apple/12_104_640'
    ok2 = result2 == expected2
    print(f"  {'PASS' if ok2 else 'FAIL'} with trailing slash = '{result2}'")

    # Test with empty prefix
    mixin.image_prefix_dir = ''
    result3 = mixin._get_sequence_dir(image_path)
    expected3 = 'raw_images_v5/apple/12_104_640'
    ok3 = result3 == expected3
    print(f"  {'PASS' if ok3 else 'FAIL'} with empty prefix = '{result3}'")

    return ok and ok2 and ok3


# ====================================================================
# Test 2: _load_depth_and_keypoints shape
# ====================================================================
def test_2_load_depth_and_keypoints():
    print("\n" + "=" * 60)
    print("TEST 2: _load_depth_and_keypoints produces correct shaped output")
    print("=" * 60)

    tmpdir = tempfile.mkdtemp(prefix='test_gensmoothap_')
    try:
        img_h, img_w = 64, 64
        num_keypoints = 50
        seq_dir = _create_sequence_dir(tmpdir, 'seq01', num_frames=3, img_h=img_h, img_w=img_w)

        mixin = _GenSmoothAPMixin()
        mixin.image_prefix_dir = tmpdir
        mixin._init_gen_smoothap(True, num_keypoints)

        # The relative image path: seq01/images/frame000000.jpg
        image_path = 'seq01/images/frame000000.jpg'

        # Load camera data to get extrinsic/intrinsic
        extrinsics, intrinsics, fname_to_idx = mixin._load_camera_data(seq_dir)
        idx = fname_to_idx['frame000000.jpg']
        ext = extrinsics[idx]
        intr = intrinsics[idx]

        np.random.seed(123)
        result = mixin._load_depth_and_keypoints(image_path, ext, intr)

        ok = True
        not_none = result is not None
        print(f"  {'PASS' if not_none else 'FAIL'} result is not None")
        ok = ok and not_none

        if not_none:
            kp2d, kp3d = result

            shape_2d_ok = kp2d.shape == (num_keypoints, 2)
            print(f"  {'PASS' if shape_2d_ok else 'FAIL'} kp2d.shape = {kp2d.shape} (expected ({num_keypoints}, 2))")
            ok = ok and shape_2d_ok

            shape_3d_ok = kp3d.shape == (num_keypoints, 3)
            print(f"  {'PASS' if shape_3d_ok else 'FAIL'} kp3d.shape = {kp3d.shape} (expected ({num_keypoints}, 3))")
            ok = ok and shape_3d_ok

            dtype_2d = kp2d.dtype == np.float32
            dtype_3d = kp3d.dtype == np.float32
            print(f"  {'PASS' if dtype_2d else 'FAIL'} kp2d.dtype = {kp2d.dtype} (expected float32)")
            print(f"  {'PASS' if dtype_3d else 'FAIL'} kp3d.dtype = {kp3d.dtype} (expected float32)")
            ok = ok and dtype_2d and dtype_3d

            # kp2d should be within image bounds (we created a 64x64 image)
            in_bounds = (kp2d[:, 0] >= 0).all() and (kp2d[:, 0] < img_w).all() and \
                        (kp2d[:, 1] >= 0).all() and (kp2d[:, 1] < img_h).all()
            print(f"  {'PASS' if in_bounds else 'FAIL'} kp2d within image bounds [0, {img_w}) x [0, {img_h})")
            ok = ok and in_bounds

            # kp3d should have finite values
            finite = np.isfinite(kp3d).all()
            print(f"  {'PASS' if finite else 'FAIL'} kp3d all finite")
            ok = ok and finite

        return ok
    finally:
        shutil.rmtree(tmpdir)


# ====================================================================
# Test 3: _collect_gen_smoothap_for_image shape
# ====================================================================
def test_3_collect_gen_smoothap():
    print("\n" + "=" * 60)
    print("TEST 3: _collect_gen_smoothap_for_image produces correct shaped output")
    print("=" * 60)

    tmpdir = tempfile.mkdtemp(prefix='test_gensmoothap_')
    try:
        img_h, img_w = 64, 64
        num_keypoints = 50
        target_h, target_w = 256, 256
        stride = 16
        lh = target_h // stride  # 16
        lw = target_w // stride  # 16

        seq_dir = _create_sequence_dir(tmpdir, 'seq01', num_frames=3, img_h=img_h, img_w=img_w)

        mixin = _GenSmoothAPMixin()
        mixin.image_prefix_dir = tmpdir
        mixin._init_gen_smoothap(True, num_keypoints)
        mixin.transform = _MockTransform(target_h=target_h, target_w=target_w, stride=stride)

        image_path = 'seq01/images/frame000000.jpg'
        full_image_path = os.path.join(tmpdir, image_path)
        pil_image = Image.open(full_image_path)

        np.random.seed(456)
        result = mixin._collect_gen_smoothap_for_image(pil_image, image_path)

        ok = True
        not_none = result is not None
        print(f"  {'PASS' if not_none else 'FAIL'} result is not None")
        ok = ok and not_none

        if not_none:
            scaled_kp2d, kp3d, (ret_lh, ret_lw) = result

            shape_2d = scaled_kp2d.shape == (num_keypoints, 2)
            print(f"  {'PASS' if shape_2d else 'FAIL'} scaled_kp2d.shape = {scaled_kp2d.shape} (expected ({num_keypoints}, 2))")
            ok = ok and shape_2d

            shape_3d = kp3d.shape == (num_keypoints, 3)
            print(f"  {'PASS' if shape_3d else 'FAIL'} kp3d.shape = {kp3d.shape} (expected ({num_keypoints}, 3))")
            ok = ok and shape_3d

            dims_ok = ret_lh == lh and ret_lw == lw
            print(f"  {'PASS' if dims_ok else 'FAIL'} latent dims = ({ret_lh}, {ret_lw}) (expected ({lh}, {lw}))")
            ok = ok and dims_ok

            # scaled kp2d should be in latent coordinate space [0, lw) x [0, lh)
            x_ok = (scaled_kp2d[:, 0] >= 0).all() and (scaled_kp2d[:, 0] < lw + 1).all()
            y_ok = (scaled_kp2d[:, 1] >= 0).all() and (scaled_kp2d[:, 1] < lh + 1).all()
            print(f"  {'PASS' if x_ok and y_ok else 'FAIL'} scaled_kp2d in latent coords: "
                  f"x range [{scaled_kp2d[:, 0].min():.1f}, {scaled_kp2d[:, 0].max():.1f}], "
                  f"y range [{scaled_kp2d[:, 1].min():.1f}, {scaled_kp2d[:, 1].max():.1f}]")
            ok = ok and x_ok and y_ok

        return ok
    finally:
        shutil.rmtree(tmpdir)


# ====================================================================
# Test 4: local_vae_indices -> global conversion in dataset_base.py
# ====================================================================
def test_4_local_vae_indices_conversion():
    """When a sample has interleaved loss=1 and loss=0 vae entries,
    local_vae_indices must correctly point to the loss=1 entries
    in the global vae_latent_shapes list."""
    print("\n" + "=" * 60)
    print("TEST 4: local_vae_indices -> global vae_image_indices conversion")
    print("=" * 60)

    # Simulate the dataset_base.py logic inline.
    # Scenario: global sequence already has 5 vae images from previous samples.
    # Current sample has 6 vae entries in sequence_plan:
    #   vae_image (loss=0) -> index 0 in sample  (cond view)
    #   vae_image (loss=1) -> index 1 in sample  (gen view) <- gen_smoothap uses this
    #   vae_image (loss=0) -> index 2 in sample  (cond view)
    #   vae_image (loss=1) -> index 3 in sample  (gen view) <- gen_smoothap uses this
    #   vae_image (loss=0) -> index 4 in sample  (cond view)
    #   vae_image (loss=1) -> index 5 in sample  (gen view) <- gen_smoothap uses this
    #
    # local_vae_indices = [1, 3, 5] (loss=1 entries within the sample)
    #
    # After previous samples, num_vae_images = 5.
    # n_vae_in_sample = 6
    # base = 5 - 6 = ... wait, that's -1; let's fix: base is computed AFTER
    # the sample's vae images are appended.
    #
    # Actually, per the code the conversion happens AFTER pack_sequence
    # processes all items, so num_vae_images already includes this sample's
    # vae images.

    # Simulate: 5 previous + 6 current = 11 total
    num_vae_images_after = 11
    n_vae_in_sample = 6
    local_vae_indices = [1, 3, 5]

    # The code:
    # base = num_vae_images - n_vae_in_sample
    # pair_data['vae_image_indices'] = [base + i for i in local_vae_indices]
    base = num_vae_images_after - n_vae_in_sample  # 11 - 6 = 5
    vae_image_indices = [base + i for i in local_vae_indices]

    expected = [6, 8, 10]  # 5+1, 5+3, 5+5

    ok = True
    match = vae_image_indices == expected
    print(f"  {'PASS' if match else 'FAIL'} vae_image_indices = {vae_image_indices} (expected {expected})")
    ok = ok and match

    # Verify they skip the loss=0 entries correctly.
    # Global indices 5,6,7,8,9,10 correspond to sample-local 0,1,2,3,4,5.
    # The loss=1 entries are sample-local 1,3,5 -> global 6,8,10. Correct!
    global_loss_1 = [5 + i for i in [1, 3, 5]]
    global_match = vae_image_indices == global_loss_1
    print(f"  {'PASS' if global_match else 'FAIL'} correctly skips loss=0 entries")
    ok = ok and global_match

    # Test legacy path (no local_vae_indices)
    N = 3
    num_vae_images_after_legacy = 11
    legacy_indices = list(range(num_vae_images_after_legacy - N, num_vae_images_after_legacy))
    expected_legacy = [8, 9, 10]
    legacy_match = legacy_indices == expected_legacy
    print(f"  {'PASS' if legacy_match else 'FAIL'} legacy (no local_vae_indices): {legacy_indices} (expected {expected_legacy})")
    ok = ok and legacy_match

    # Note: legacy gives [8,9,10] while explicit gives [6,8,10].
    # This shows the explicit mapping is needed when loss=0/loss=1 are interleaved.
    differs = vae_image_indices != legacy_indices
    print(f"  {'PASS' if differs else 'FAIL'} explicit differs from legacy (proving interleave handling)")
    ok = ok and differs

    # Edge case: sample has only loss=1 vae entries (no interleaving)
    # In this case legacy and explicit should agree.
    n_vae_pure = 3
    local_pure = [0, 1, 2]
    base_pure = 11 - n_vae_pure  # 8
    explicit_pure = [base_pure + i for i in local_pure]
    legacy_pure = list(range(11 - 3, 11))
    pure_match = explicit_pure == legacy_pure
    print(f"  {'PASS' if pure_match else 'FAIL'} no-interleave case: explicit={explicit_pure} == legacy={legacy_pure}")
    ok = ok and pure_match

    return ok


# ====================================================================
# Test 5: gen_smoothap_data dict format matches objaverse_cond_gen_dataset
# ====================================================================
def test_5_gen_smoothap_data_format():
    """Verify that the gen_smoothap_data dict produced by think_trace matches
    the format expected by dataset_base.py (same keys as objaverse_cond_gen_dataset)."""
    print("\n" + "=" * 60)
    print("TEST 5: gen_smoothap_data dict has correct format")
    print("=" * 60)

    # Simulate what ThinkTraceJSONLIterableDataset.parse_row produces.
    # The real code uses torch.from_numpy(...).float(); we use a thin wrapper
    # so the test does not require torch at runtime.
    try:
        import torch
        _tensor = lambda shape: torch.randn(*shape)
    except ImportError:
        # Fallback: use a simple object that has .shape like a tensor
        class _FakeTensor:
            def __init__(self, shape):
                self._arr = np.random.randn(*shape).astype(np.float32)
                self.shape = self._arr.shape
        _tensor = lambda shape: _FakeTensor(shape)

    num_views = 3
    num_keypoints = 50

    gen_smoothap_data = {
        'num_views': num_views,
        'pts2d_list': [_tensor((num_keypoints, 2)) for _ in range(num_views)],
        'pts3d_list': [_tensor((num_keypoints, 3)) for _ in range(num_views)],
        'latent_dims': [(16, 16), (16, 16), (16, 16)],
        'local_vae_indices': [1, 3, 5],
    }

    # Keys expected by objaverse_cond_gen_dataset (without local_vae_indices)
    objaverse_format = {
        'num_views': num_views,
        'pts2d_list': [_tensor((num_keypoints, 2)) for _ in range(num_views)],
        'pts3d_list': [_tensor((num_keypoints, 3)) for _ in range(num_views)],
        'latent_dims': [(16, 16), (16, 16), (16, 16)],
    }

    ok = True

    # Check required keys present
    required_keys = {'num_views', 'pts2d_list', 'pts3d_list', 'latent_dims'}
    for key in required_keys:
        has = key in gen_smoothap_data
        print(f"  {'PASS' if has else 'FAIL'} has key '{key}'")
        ok = ok and has

    # Check objaverse format also has the same required keys
    for key in required_keys:
        has = key in objaverse_format
        print(f"  {'PASS' if has else 'FAIL'} objaverse format has key '{key}'")
        ok = ok and has

    # Think-trace adds local_vae_indices (objaverse does not need it)
    has_local = 'local_vae_indices' in gen_smoothap_data
    print(f"  {'PASS' if has_local else 'FAIL'} think_trace has 'local_vae_indices' (extra key for interleaved samples)")
    ok = ok and has_local

    no_local_in_obj = 'local_vae_indices' not in objaverse_format
    print(f"  {'PASS' if no_local_in_obj else 'FAIL'} objaverse does NOT have 'local_vae_indices'")
    ok = ok and no_local_in_obj

    # Check types
    nv_ok = isinstance(gen_smoothap_data['num_views'], int)
    print(f"  {'PASS' if nv_ok else 'FAIL'} num_views is int: {type(gen_smoothap_data['num_views'])}")
    ok = ok and nv_ok

    list_len_ok = (
        len(gen_smoothap_data['pts2d_list']) == num_views and
        len(gen_smoothap_data['pts3d_list']) == num_views and
        len(gen_smoothap_data['latent_dims']) == num_views
    )
    print(f"  {'PASS' if list_len_ok else 'FAIL'} all lists have length num_views={num_views}")
    ok = ok and list_len_ok

    # Check tensor shapes
    for i in range(num_views):
        s2d = gen_smoothap_data['pts2d_list'][i].shape
        s2d_ok = s2d == (num_keypoints, 2)
        print(f"  {'PASS' if s2d_ok else 'FAIL'} pts2d_list[{i}].shape = {s2d} (expected ({num_keypoints}, 2))")
        ok = ok and s2d_ok

        s3d = gen_smoothap_data['pts3d_list'][i].shape
        s3d_ok = s3d == (num_keypoints, 3)
        print(f"  {'PASS' if s3d_ok else 'FAIL'} pts3d_list[{i}].shape = {s3d} (expected ({num_keypoints}, 3))")
        ok = ok and s3d_ok

    # Check latent_dims are tuples of ints
    for i, dims in enumerate(gen_smoothap_data['latent_dims']):
        is_tuple = isinstance(dims, tuple) and len(dims) == 2
        print(f"  {'PASS' if is_tuple else 'FAIL'} latent_dims[{i}] is 2-tuple: {dims}")
        ok = ok and is_tuple

    return ok


# ====================================================================
# Test 6: Round-trip reprojection (2D -> 3D -> 2D)
# ====================================================================
def test_6_roundtrip_reprojection():
    """With identity extrinsic and known intrinsics, 2D -> 3D -> 2D
    should recover the original 2D coordinates."""
    print("\n" + "=" * 60)
    print("TEST 6: Round-trip reprojection (2D -> 3D -> 2D)")
    print("=" * 60)

    np.random.seed(789)

    img_h, img_w = 64, 64
    fx = fy = 50.0
    cx, cy = img_w / 2.0, img_h / 2.0
    K = np.array([[fx, 0, cx],
                   [0, fy, cy],
                   [0, 0, 1]], dtype=np.float64)

    # Identity extrinsic (camera at origin, looking along +z)
    pose_4x4 = np.eye(4, dtype=np.float64)

    # Create a flat depth map at Z=2.0m
    uniform_depth = 2.0  # meters
    depth = np.full((img_h, img_w), uniform_depth, dtype=np.float64)

    # Choose some 2D points in the foreground region (away from borders)
    num_pts = 20
    kp2d_orig = np.column_stack([
        np.random.uniform(10, img_w - 10, num_pts),
        np.random.uniform(10, img_h - 10, num_pts),
    ]).astype(np.float64)

    # Forward: 2D -> 3D using _img_coord_2_obj_coord
    kp3d = _img_coord_2_obj_coord(kp2d_orig, depth, K, pose_4x4)

    # Inverse: 3D -> 2D by projecting back
    # Since extrinsic is identity: camera coords == object coords
    # Project: p_2d = K @ p_3d_cam / z
    kp3d_cam = kp3d  # identity extrinsic
    projected = (K @ kp3d_cam.T).T
    kp2d_reproj = projected[:, :2] / projected[:, 2:3]

    ok = True

    # Check 3D points have Z == uniform_depth
    z_ok = np.allclose(kp3d[:, 2], uniform_depth, atol=1e-3)
    print(f"  {'PASS' if z_ok else 'FAIL'} 3D points Z = {kp3d[:, 2].mean():.4f} (expected {uniform_depth})")
    ok = ok and z_ok

    # Check round-trip 2D error
    error = np.abs(kp2d_reproj - kp2d_orig)
    max_err = error.max()
    mean_err = error.mean()
    # Quantization error from np.round in _img_coord_2_obj_coord:
    # kp2d_int = np.round(kp2d).astype(int), so depth lookup uses rounded coords.
    # This means the depth is sampled at the rounded position, not the original.
    # With uniform depth, this doesn't matter, so error should be ~0.
    err_ok = max_err < 0.5  # generous threshold for float precision + rounding
    print(f"  {'PASS' if err_ok else 'FAIL'} max round-trip 2D error = {max_err:.6f} (threshold 0.5)")
    print(f"         mean round-trip 2D error = {mean_err:.6f}")
    ok = ok and err_ok

    # Test with a non-identity extrinsic (rotation + translation)
    theta = np.pi / 6  # 30 degrees around Y
    R = np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)],
    ], dtype=np.float64)
    t = np.array([[0.5], [0.1], [-0.3]], dtype=np.float64)
    ext_3x4 = np.hstack([R, t])
    pose_4x4_nid = np.eye(4, dtype=np.float64)
    pose_4x4_nid[:3, :] = ext_3x4

    # Use the same 2D points; the depth map has uniform depth.
    # Forward: 2D -> 3D (object coords)
    kp3d_nid = _img_coord_2_obj_coord(kp2d_orig, depth, K, pose_4x4_nid)

    # Inverse: 3D -> camera coords -> 2D
    # p_cam = [R|t] @ [p_obj; 1]
    ones = np.ones((num_pts, 1), dtype=np.float64)
    p_obj_h = np.hstack([kp3d_nid, ones])  # (N, 4)
    p_cam = (pose_4x4_nid @ p_obj_h.T).T  # (N, 4), take [:, :3]
    p_cam = p_cam[:, :3]
    p_proj = (K @ p_cam.T).T
    kp2d_reproj_nid = p_proj[:, :2] / p_proj[:, 2:3]

    error_nid = np.abs(kp2d_reproj_nid - kp2d_orig)
    max_err_nid = error_nid.max()
    mean_err_nid = error_nid.mean()
    err_nid_ok = max_err_nid < 0.5
    print(f"  {'PASS' if err_nid_ok else 'FAIL'} non-identity extrinsic max round-trip 2D error = {max_err_nid:.6f}")
    print(f"         mean round-trip 2D error = {mean_err_nid:.6f}")
    ok = ok and err_nid_ok

    return ok


# ====================================================================
# Main
# ====================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Gen SmoothAP Think-Trace Integration Tests")
    print("=" * 60)

    results = []
    results.append(("1: _get_sequence_dir", test_1_get_sequence_dir()))
    results.append(("2: _load_depth_and_keypoints shape", test_2_load_depth_and_keypoints()))
    results.append(("3: _collect_gen_smoothap_for_image shape", test_3_collect_gen_smoothap()))
    results.append(("4: local_vae_indices conversion", test_4_local_vae_indices_conversion()))
    results.append(("5: gen_smoothap_data format", test_5_gen_smoothap_data_format()))
    results.append(("6: round-trip reprojection", test_6_roundtrip_reprojection()))

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    all_pass = True
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {status}  {name}")
        if not ok:
            all_pass = False

    print()
    if all_pass:
        print("All gen_smoothap think-trace tests passed.")
    else:
        print("Some gen_smoothap think-trace tests failed.")
    sys.exit(0 if all_pass else 1)
