import io
import json
import os
import re
import traceback
from PIL import Image, ImageFile, PngImagePlugin

import pyarrow.parquet as pq

from .interleave_t2i_dataset import InterleavedBaseIterableDataset
from ..data_utils import pil_img2rgb
from ..distributed_iterable_dataset import DistributedIterableDataset
import numpy as np
import torch

from ..parquet_utils import init_arrow_pf_fs
from .objaverse_corr_dataset import _img_coord_2_obj_coord


Image.MAX_IMAGE_PIXELS = 200000000
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2 ** 20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte


class _GenSmoothAPMixin:
    """Shared gen_smoothap helpers for ThinkTrace datasets.

    Requires self.image_prefix_dir, self.num_keypoints,
    self.enable_gen_smoothap, self.transform (VAE ImageTransform).
    """

    def _init_gen_smoothap(self, enable_gen_smoothap, num_keypoints):
        self.enable_gen_smoothap = enable_gen_smoothap
        self.num_keypoints = num_keypoints
        self._camera_cache = {}

    @staticmethod
    def _normalize_frame_name(filename):
        """Strip _source/_target suffix from track_image filenames."""
        return re.sub(r'_(source|target)(?=\.\w+$)', '', filename)

    def _get_sequence_dir(self, image_path):
        """Get sequence directory from a relative image path.

        E.g. 'data/raw_images_v5/apple/12_104_640/images/frame000003.jpg'
          -> '{image_prefix_dir}/data/raw_images_v5/apple/12_104_640'

        For track_images (task4), paths have an extra subdirectory level:
        'data/raw_images_v5/apple/12_104_640/track_images/5/frame000060_source.jpg'
          -> need 3 dirname levels instead of 2

        In tar mode, returns tar-relative path (e.g. 'apple/12_104_640').
        """
        if getattr(self, 'tar_reader', None):
            # tar mode: convert to tar member prefix
            tar_path = self._to_tar_path(image_path)  # 'apple/.../images/frame.jpg'
            if '/track_images/' in tar_path:
                return os.path.dirname(os.path.dirname(os.path.dirname(tar_path)))
            return os.path.dirname(os.path.dirname(tar_path))

        full = os.path.join(self.image_prefix_dir, image_path)
        if '/track_images/' in image_path:
            return os.path.dirname(os.path.dirname(os.path.dirname(full)))
        return os.path.dirname(os.path.dirname(full))

    def _get_data_sequence_dir(self, image_path):
        """Get sequence dir for depth/masks/camera data.

        Falls back to original/ for track_images paths, since raw_images_v5/
        is a sparse subset and track_images can reference frames not in it.
        """
        seq_dir = self._get_sequence_dir(image_path)
        if '/track_images/' in image_path:
            seq_dir = re.sub(r'/raw_images_v\d+/', '/original/', seq_dir)
        return seq_dir

    def _load_camera_data(self, sequence_dir):
        """Load and cache camera_poses.npz for a sequence."""
        if sequence_dir not in self._camera_cache:
            if getattr(self, 'tar_reader', None):
                member = sequence_dir.rstrip('/') + '/camera_poses.npz'
                data = self.tar_reader.read_bytes(member)
                if data is None:
                    return None
                npz = np.load(io.BytesIO(data), allow_pickle=True)
            else:
                npz_path = os.path.join(sequence_dir, 'camera_poses.npz')
                npz = np.load(npz_path, allow_pickle=True)
            fname_to_idx = {str(f): i for i, f in enumerate(npz['filenames'])}
            self._camera_cache[sequence_dir] = (
                npz['extrinsics'],   # (N, 3, 4)
                npz['intrinsics'],   # (N, 3, 3)
                fname_to_idx,
            )
        return self._camera_cache[sequence_dir]

    @staticmethod
    def _scale_intrinsics(K, depth_shape):
        """Scale K from DA3 process_res=504 calibration to actual depth resolution.

        DA3 outputs intrinsics at its internal processing resolution (cx~w/2,
        cy~h/2 at that resolution).  The depth map is resized back to the
        original image resolution, but K is not.  This rescales fx, fy, cx, cy
        so that K matches the depth/image dimensions.
        """
        actual_h, actual_w = depth_shape[:2]
        calib_w = K[0, 2] * 2   # cx ≈ w/2 at calibration res
        calib_h = K[1, 2] * 2   # cy ≈ h/2 at calibration res
        scale_x = actual_w / calib_w
        scale_y = actual_h / calib_h
        K_scaled = K.copy()
        K_scaled[0, 0] *= scale_x  # fx
        K_scaled[0, 2] *= scale_x  # cx
        K_scaled[1, 1] *= scale_y  # fy
        K_scaled[1, 2] *= scale_y  # cy
        return K_scaled

    def _load_depth_and_keypoints(self, image_path, extrinsic, intrinsic):
        """Load depth + optional mask, sample keypoints, back-project to 3D.

        Returns (kp2d, kp3d) or None on failure.
        """
        seq_dir = self._get_data_sequence_dir(image_path)
        frame_stem = os.path.splitext(self._normalize_frame_name(os.path.basename(image_path)))[0]

        tar = getattr(self, 'tar_reader', None)

        if tar and not '/track_images/' in image_path:
            # Tar mode (only for raw_images_v5, not original/ fallback)
            depth_member = f"{seq_dir}/depth/{frame_stem}.png"
            if not tar.exists(depth_member):
                return None
            try:
                depth_data = tar.read_bytes(depth_member)
                depth = np.array(Image.open(io.BytesIO(depth_data))).astype(np.float32) / 1000.0
            except Exception:
                return None

            intrinsic = self._scale_intrinsics(intrinsic, depth.shape)

            # Try mask: .jpg then .png
            mask_member = f"{seq_dir}/masks/{frame_stem}.jpg"
            if not tar.exists(mask_member):
                mask_member = f"{seq_dir}/masks/{frame_stem}.png"
            if tar.exists(mask_member):
                mask_data = tar.read_bytes(mask_member)
                mask = np.array(Image.open(io.BytesIO(mask_data)).convert('L'))
                fg = mask > 0
            else:
                fg = depth > 0
        else:
            # Filesystem mode (or original/ fallback for track_images)
            depth_path = os.path.join(seq_dir, 'depth', frame_stem + '.png')
            mask_path = os.path.join(seq_dir, 'masks', frame_stem + '.jpg')
            if not os.path.isfile(mask_path):
                mask_path = os.path.join(seq_dir, 'masks', frame_stem + '.png')

            if not os.path.isfile(depth_path):
                return None

            try:
                depth = np.array(Image.open(depth_path)).astype(np.float32) / 1000.0
            except Exception:
                return None

            intrinsic = self._scale_intrinsics(intrinsic, depth.shape)

            if os.path.isfile(mask_path):
                mask = np.array(Image.open(mask_path).convert('L'))
                fg = mask > 0
            else:
                fg = depth > 0

        kp2d = np.stack(np.where(fg), -1)[:, ::-1].copy()  # (N, 2) as (x, y)
        if len(kp2d) == 0:
            return None

        replace = len(kp2d) < self.num_keypoints
        chosen = np.random.choice(len(kp2d), self.num_keypoints, replace=replace)
        kp2d = kp2d[chosen].astype(np.float32)

        # extrinsic (3,4) -> (4,4)
        pose_4x4 = np.eye(4, dtype=np.float32)
        pose_4x4[:3, :] = extrinsic

        kp3d = _img_coord_2_obj_coord(kp2d, depth, intrinsic, pose_4x4)
        return kp2d, kp3d.astype(np.float32)

    def _collect_gen_smoothap_for_image(self, image, image_path):
        """Collect gen_smoothap keypoint data for one image.

        Returns (scaled_kp2d, kp3d, (lh, lw)) or None.
        """
        try:
            vae_tensor = self.transform(image)
            h, w = vae_tensor.shape[1:]
            lh, lw = h // self.transform.stride, w // self.transform.stride
            orig_w, orig_h = image.size  # PIL (width, height)

            seq_dir = self._get_data_sequence_dir(image_path)
            extrinsics, intrinsics, fname_to_idx = self._load_camera_data(seq_dir)

            frame_name = self._normalize_frame_name(os.path.basename(image_path))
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


class ThinkTraceJSONLIterableDataset(_GenSmoothAPMixin, InterleavedBaseIterableDataset, DistributedIterableDataset):
    def __init__(
        self,
        dataset_name,
        transform,
        tokenizer,
        vit_transform,
        jsonl_path_list,
        data_dir_list,
        num_used_data,
        local_rank=0,
        world_size=1,
        num_workers=8,
        data_status=None,
        shuffle_lines=True,
        shuffle_seed=0,
        image_prefix_dir=None,
        enable_gen_smoothap=False,
        num_keypoints=3000,
        tar_dir=None,
    ):
        """
        Dataset for think-trace style JSONL files with interleaved text and images.

        Args:
            dataset_name: Name of the dataset
            transform: Transform for VAE images
            tokenizer: Text tokenizer
            vit_transform: Transform for VIT images
            jsonl_path_list: List of JSONL file paths
            data_dir_list: List of base directories (should match jsonl_path_list)
            num_used_data: List of number of samples to use from each JSONL. If a value is None or non-positive, all data from that JSONL will be used.
            image_prefix_dir: Absolute path to prepend to relative image paths
            enable_gen_smoothap: Enable gen_smoothap_data output for VAE images
            num_keypoints: Number of keypoints to sample per image for gen_smoothap
            tar_dir: Optional directory containing per-category .tar files for tar-based reading
            Other args: Standard distributed dataset args
        """
        DistributedIterableDataset.__init__(self, dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.image_prefix_dir = image_prefix_dir or ""
        self._init_gen_smoothap(enable_gen_smoothap, num_keypoints)

        # Tar-based image reading
        if tar_dir:
            from .co3d_tar_reader import CO3DTarReader
            self.tar_reader = CO3DTarReader.get_shared(tar_dir)
        else:
            self.tar_reader = None
        
        self.start_of_image = tokenizer.convert_tokens_to_ids('<|vision_start|>')
        self.end_of_image = tokenizer.convert_tokens_to_ids('<|vision_end|>')
        self.im_start = tokenizer.convert_tokens_to_ids('<|im_start|>')
        
        self.data_paths = self.get_data_paths(
            jsonl_path_list,
            num_used_data, 
            shuffle_lines,
            shuffle_seed,
        )
        self.set_epoch()

    def get_data_paths(self, jsonl_path_list, num_used_data, shuffle_lines, shuffle_seed):
        data_paths = []
        if not isinstance(num_used_data, list):
            num_used_data = [num_used_data] * len(jsonl_path_list)

        for jsonl_path, num_data_point in zip(jsonl_path_list, num_used_data):
            with open(jsonl_path, 'r') as f:
                raw_data = f.readlines()
            if shuffle_lines:
                self.rng.seed(shuffle_seed)
                self.rng.shuffle(raw_data)
            
            # Convert 'None' string to None type
            if num_data_point == 'None':
                num_data_point = None

            if num_data_point is not None and int(num_data_point) > 0:
                raw_data = raw_data[:int(num_data_point)]

            data_paths.extend(raw_data)
        return data_paths

    def extract_image_references(self, text):
        """Extract image references from text like <image_start>[problem_image_1]<image_end>"""
        pattern = r'<image_start>\[([^\]]+)\]<image_end>'
        matches = re.findall(pattern, text)
        return matches

    def replace_image_references(self, text):
        """Replace image references with placeholder tokens for processing"""
        pattern = r'<image_start>\[([^\]]+)\]<image_end>'
        # Replace with a special placeholder that we'll process later
        return re.sub(pattern, '<IMAGE_PLACEHOLDER>', text)

    def remove_thought_patterns(self, text):
        """Remove THOUGHT x: patterns from text"""
        # Remove patterns like "THOUGHT 1:", "THOUGHT 2:", etc.
        pattern = r'THOUGHT\s*\d+:\s*'
        return re.sub(pattern, '', text)

    def _to_tar_path(self, image_path):
        """Convert JSONL relative path to tar member path.

        'data/raw_images_v5/apple/...' -> 'apple/...'
        """
        parts = image_path.split('/', 2)
        return parts[2] if len(parts) > 2 else image_path

    def load_image_safely(self, data_item, image_key):
        """Load image with null checking and path resolution"""
        if image_key not in data_item or data_item[image_key] is None:
            return None

        image_path = data_item[image_key]

        try:
            if self.tar_reader:
                tar_path = self._to_tar_path(image_path)
                img = self.tar_reader.open_image(tar_path)
                if img is None:
                    print(f"Image not found in tar: {tar_path}")
                    return None
                return pil_img2rgb(img)
            else:
                full_path = os.path.join(self.image_prefix_dir, image_path)
                return pil_img2rgb(Image.open(full_path))
        except Exception as e:
            print(f"Failed to load image {image_path}: {e}")
            return None

    def parse_row(self, json_line):
        """Parse a single JSON line into the required format"""
        try:
            data_item = json.loads(json_line.strip())
        except:
            traceback.print_exc()
            return {}

        # Extract the main fields
        prompt = (
            "You are an AI reasoning assistant capable of step-by-step interleaved text and visual chain of thought. "
            "Wrap your reasoning with <think></think> tokens. "
            "Provide your final answer in the format '<answer>Final Answer: <answer here></answer>'."
        )
        question = data_item.get('Question', '')
        question = f'Question: {question}'
        reasoning_trace = data_item.get('Text Reasoning Trace', '')
        reasoning_trace = f'{reasoning_trace}'
        final_answer = data_item.get('Final Answer', '')
        final_answer = f'<answer>Final Answer: {final_answer}</answer>'

        if not question or not reasoning_trace or not final_answer:
            return {}

        # Build the sequence
        data = self._init_data()

        # 0. Add prompt, system prompt does not need loss
        data = self._add_text(data, prompt, need_loss=False, enable_cfg=True)

        # 1. Add question (with image parsing)
        question_image_refs = self.extract_image_references(question)
        if question_image_refs:
            clean_question = self.replace_image_references(question)
            question_text_parts = clean_question.split('<IMAGE_PLACEHOLDER>')
            
            if len(question_text_parts) != len(question_image_refs) + 1:
                print(f"Mismatch in question: text parts {len(question_text_parts)}, images {len(question_image_refs)}")
                return {}

            question_images = []
            for image_ref in question_image_refs:
                image = self.load_image_safely(data_item, image_ref)
                if image is None:
                    print(f"Skipping sample due to missing image in question: {image_ref}")
                    return {}
                question_images.append(image)


            for i, text_part in enumerate(question_text_parts):
                if text_part.strip():
                    # Question text has no loss, so no need for vision start prediction
                    data = self._add_text(data, text_part.strip(), need_loss=False, enable_cfg=True)
                if i < len(question_images):
                    data = self._add_image(
                        data, question_images[i], 
                        need_loss=False, # No loss for question images
                        need_vae=False,   # VAE conditioning
                        need_vit=True,   # VIT understanding
                        enable_cfg=True,
                    )
        else:
            # Original behavior if no images in question
            data = self._add_text(data, question, need_loss=False, enable_cfg=True)
        
        # 2. Interleave text parts and images from reasoning trace
        image_refs = self.extract_image_references(reasoning_trace)
        
        loaded_images = []
        for image_ref in image_refs:
            image = self.load_image_safely(data_item, image_ref)
            if image is not None:
                loaded_images.append(image)
            else:
                # If image fails to load, skip this sample
                print(f"Skipping sample due to missing image: {image_ref}")
                return {}

        # Clean reasoning trace by removing image references for text processing
        clean_reasoning_trace = self.replace_image_references(reasoning_trace)
        
        # Remove THOUGHT patterns from the reasoning trace
        clean_reasoning_trace = self.remove_thought_patterns(clean_reasoning_trace)
        
        # Append final answer to the reasoning trace
        # clean_reasoning_trace += f"\n\nFinal Answer: {final_answer}"
        
        # Split reasoning trace by image placeholders to interleave text and images
        text_parts = clean_reasoning_trace.split('<IMAGE_PLACEHOLDER>')
        
        if len(text_parts) != len(loaded_images) + 1:
            print(f"Mismatch between text parts ({len(text_parts)}) and images ({len(loaded_images)})")
            return {}

        # 4. Interleave text parts and images from reasoning trace
        scaled_kp2d_gen = []
        kp3d_gen = []
        latent_dims_gen = []
        local_vae_indices = []
        vae_count = 0

        for i, text_part in enumerate(text_parts):
            # Add text part if not empty
            if text_part.strip():
                # Wrap reasoning text with <think></think> tokens
                wrapped_text = f"<think>{text_part.strip()}</think>"

                # Determine what the im_end token should predict
                if i < len(loaded_images):
                    # If this text part is followed by an image, predict vision_start
                    next_token_label = self.start_of_image
                elif i == len(text_parts) - 1:
                    # If this is the last text part, predict im_start for final answer
                    next_token_label = self.im_start
                else:
                    next_token_label = None

                data = self._add_text(data, wrapped_text, need_loss=True, enable_cfg=True, next_token_label=next_token_label, text_type='think')

            # Add image if available
            if i < len(loaded_images):
                # Collect gen_smoothap keypoint data
                if self.enable_gen_smoothap:
                    image_path = data_item[image_refs[i]]
                    gs_result = self._collect_gen_smoothap_for_image(
                        loaded_images[i], image_path
                    )
                    if gs_result is not None:
                        scaled_kp2d, kp3d, ldims = gs_result
                        scaled_kp2d_gen.append(scaled_kp2d)
                        kp3d_gen.append(kp3d)
                        latent_dims_gen.append(ldims)
                        local_vae_indices.append(vae_count)

                # Add image with both VAE and VIT processing for full capability
                data = self._add_image(
                    data,
                    loaded_images[i],
                    need_loss=True,  # VAE generation loss
                    need_vae=True,   # VAE conditioning
                    need_vit=True,   # VIT understanding
                    enable_cfg=True,
                )
                vae_count += 2  # need_loss + need_vae each add one vae entry

        # 5. Add final answer
        data = self._add_text(data, final_answer, need_loss=True, enable_cfg=True, text_type='answer')

        # 6. Assemble gen_smoothap_data if enough views
        if self.enable_gen_smoothap and len(scaled_kp2d_gen) >= 2:
            # Normalize kp3d: compute unified extent across all views
            all_kp3d = np.concatenate(kp3d_gen, axis=0)
            extent = np.linalg.norm(all_kp3d.max(axis=0) - all_kp3d.min(axis=0))
            if extent > 1e-6:
                kp3d_gen = [k / extent for k in kp3d_gen]

            data['gen_smoothap_data'] = {
                'num_views': len(scaled_kp2d_gen),
                'pts2d_list': [torch.from_numpy(k).float() for k in scaled_kp2d_gen],
                'pts3d_list': [torch.from_numpy(k).float() for k in kp3d_gen],
                'latent_dims': latent_dims_gen,
                'local_vae_indices': local_vae_indices,
            }

        return data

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
            for row_idx, json_line in enumerate(data_paths_per_worker_, start=row_start_id):
                try:
                    data = self.parse_row(json_line)
                    if len(data) == 0:
                        continue

                    # Check if we have any loss 
                    has_loss = any(item['loss'] for item in data['sequence_plan'])
                    if not has_loss:
                        print('No loss defined, skipped.')
                        continue

                    data['data_indexes'] = {
                        "data_indexes": row_idx,
                        "worker_id": worker_id, 
                        "dataset_name": self.dataset_name,
                    }
                    yield data

                except Exception as e:
                    print(f"Error processing row {row_idx}: {e}")
                    traceback.print_exc()
                    continue

            row_start_id = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")


class ThinkTraceParquetIterableDataset(_GenSmoothAPMixin, InterleavedBaseIterableDataset, DistributedIterableDataset):
    """
    Dataset for think-trace style Parquet files with interleaved text and images.

    Parquet schema expected:
        - pid: string (sample id)
        - question: string
        - answer: string
        - problem_image_0: struct{bytes, path}
        - resoning_thought_0: string
        - reasoning_image_0: struct{bytes, path}
        - resoning_thought_1: string
        - task: string
        - full_text_only_thought: string (optional, not used)

    Key difference from JSONL version:
        - Images are embedded as bytes in parquet, not loaded from file paths
        - Uses row_group based iteration for efficient parquet reading
    """

    def __init__(
        self,
        dataset_name,
        transform,
        tokenizer,
        vit_transform,
        data_dir_list,
        num_used_data,
        local_rank=0,
        world_size=1,
        num_workers=8,
        data_status=None,
        shuffle_lines=True,
        shuffle_seed=0,
        parquet_info=None,
        image_prefix_dir=None,
        enable_gen_smoothap=False,
        num_keypoints=3000,
    ):
        """
        Args:
            dataset_name: Name of the dataset
            transform: Transform for VAE images
            tokenizer: Text tokenizer
            vit_transform: Transform for VIT images
            data_dir_list: List of directories containing parquet files
            num_used_data: Number of parquet files to use from each directory (or None for all)
            parquet_info: Dict mapping parquet file paths to their metadata (num_row_groups).
                          If None, will be auto-detected.
            image_prefix_dir: Absolute path for resolving depth/camera paths (gen_smoothap)
            enable_gen_smoothap: Enable gen_smoothap_data output for VAE images
            num_keypoints: Number of keypoints to sample per image for gen_smoothap
            Other args: Standard distributed dataset args
        """
        DistributedIterableDataset.__init__(self, dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.shuffle_seed = shuffle_seed
        self.image_prefix_dir = image_prefix_dir or ""
        self._init_gen_smoothap(enable_gen_smoothap, num_keypoints)

        self.start_of_image = tokenizer.convert_tokens_to_ids('<|vision_start|>')
        self.end_of_image = tokenizer.convert_tokens_to_ids('<|vision_end|>')
        self.im_start = tokenizer.convert_tokens_to_ids('<|im_start|>')

        # Get parquet file paths and build row_group index
        self.data_paths = self.get_data_paths(
            data_dir_list,
            num_used_data,
            parquet_info,
            shuffle_lines,
            shuffle_seed,
        )
        self.set_epoch(shuffle_seed)

    def get_data_paths(self, data_dir_list, num_used_data, parquet_info, shuffle_lines, shuffle_seed):
        """
        Build list of (parquet_file_path, row_group_idx) tuples for iteration.

        If parquet_info is provided, use it. Otherwise, auto-detect row_groups.
        """
        if not isinstance(num_used_data, list):
            num_used_data = [num_used_data] * len(data_dir_list)

        row_groups = []

        for data_dir, num_data in zip(data_dir_list, num_used_data):
            # Get all parquet files in directory
            if os.path.isdir(data_dir):
                parquet_files = sorted([
                    os.path.join(data_dir, f)
                    for f in os.listdir(data_dir)
                    if f.endswith('.parquet') and f.startswith('train')
                ])
            else:
                # data_dir is a single file
                parquet_files = [data_dir]

            # Limit number of files if specified
            if num_data is not None and num_data != 'None':
                num_data = int(num_data)
                if num_data > 0:
                    parquet_files = parquet_files[:num_data]

            # Build row_group index for each file
            for pq_path in parquet_files:
                if parquet_info and pq_path in parquet_info:
                    num_row_groups = parquet_info[pq_path]['num_row_groups']
                else:
                    # Auto-detect row_groups
                    try:
                        pf = pq.ParquetFile(pq_path)
                        num_row_groups = pf.metadata.num_row_groups
                    except Exception as e:
                        print(f"Error reading parquet file {pq_path}: {e}")
                        continue

                for rg_idx in range(num_row_groups):
                    row_groups.append((pq_path, rg_idx))

        # Shuffle row_groups if requested
        if shuffle_lines:
            self.rng.seed(shuffle_seed)
            self.rng.shuffle(row_groups)

        return row_groups

    def load_image_from_bytes(self, image_data):
        """Load PIL image from bytes stored in parquet."""
        if image_data is None:
            return None

        # image_data is a dict with 'bytes' and 'path' keys
        if isinstance(image_data, dict):
            img_bytes = image_data.get('bytes')
            if img_bytes is None:
                return None
        else:
            img_bytes = image_data

        try:
            return pil_img2rgb(Image.open(io.BytesIO(img_bytes)))
        except Exception as e:
            print(f"Failed to load image from bytes: {e}")
            return None

    def parse_row(self, row):
        """
        Parse a single parquet row into the required training format.

        Expected row columns:
            - question: The question text
            - answer: The answer
            - problem_image_0: dict{bytes, path} - the problem image
            - resoning_thought_0: First reasoning step text
            - reasoning_image_0: dict{bytes, path} - first reasoning image
            - resoning_thought_1: Second reasoning step text (final reasoning)
        """
        try:
            # Extract fields
            question = row.get('question', '')
            answer = row.get('answer', '')

            if not question or not answer:
                return {}

            # Load images
            problem_image = self.load_image_from_bytes(row.get('problem_image_0'))
            reasoning_image = self.load_image_from_bytes(row.get('reasoning_image_0'))

            if problem_image is None:
                print("Skipping sample: missing problem_image_0")
                return {}

            # Get reasoning thoughts
            thought_0 = row.get('resoning_thought_0', '')  # Note: typo in original data
            thought_1 = row.get('resoning_thought_1', '')

            # Build prompt
            prompt = (
                "You are an AI reasoning assistant capable of step-by-step interleaved text and visual chain of thought. "
                "Wrap your reasoning with <think></think> tokens. "
                "Provide your final answer in the format '<answer>Final Answer: <answer here></answer>'."
            )

            # Build the sequence
            data = self._init_data()

            # 1. Add system prompt (no loss)
            data = self._add_text(data, prompt, need_loss=False, enable_cfg=True)

            # 2. Add question text (no loss)
            data = self._add_text(data, f"Question: {question}", need_loss=False, enable_cfg=True)

            # 3. Add problem image (no loss, VIT only for understanding)
            data = self._add_image(
                data, problem_image,
                need_loss=False,
                need_vae=False,
                need_vit=True,
                enable_cfg=True,
            )

            # 4. Add first reasoning thought with <think> wrapper
            if thought_0.strip():
                wrapped_thought_0 = f"<think>{thought_0.strip()}</think>"

                # Determine next token: if we have reasoning image, predict vision_start
                if reasoning_image is not None:
                    next_token_label = self.start_of_image
                elif thought_1.strip():
                    next_token_label = self.im_start
                else:
                    next_token_label = self.im_start

                data = self._add_text(
                    data, wrapped_thought_0,
                    need_loss=True, enable_cfg=True,
                    next_token_label=next_token_label,
                    text_type='think'
                )

            # 5. Add reasoning image if present (with loss for generation)
            scaled_kp2d_gen = []
            kp3d_gen = []
            latent_dims_gen = []
            local_vae_indices = []
            vae_count = 0

            if reasoning_image is not None:
                # Collect gen_smoothap keypoint data
                if self.enable_gen_smoothap and self.image_prefix_dir:
                    reasoning_image_data = row.get('reasoning_image_0')
                    img_path = reasoning_image_data.get('path') if isinstance(reasoning_image_data, dict) else None
                    if img_path:
                        gs_result = self._collect_gen_smoothap_for_image(
                            reasoning_image, img_path
                        )
                        if gs_result is not None:
                            s_kp2d, kp3d, ldims = gs_result
                            scaled_kp2d_gen.append(s_kp2d)
                            kp3d_gen.append(kp3d)
                            latent_dims_gen.append(ldims)
                            local_vae_indices.append(vae_count)

                data = self._add_image(
                    data, reasoning_image,
                    need_loss=True,   # VAE generation loss
                    need_vae=True,    # VAE conditioning
                    need_vit=True,    # VIT understanding
                    enable_cfg=True,
                )
                vae_count += 2  # need_loss + need_vae each add one vae entry

            # 6. Add second reasoning thought if present
            if thought_1.strip():
                wrapped_thought_1 = f"<think>{thought_1.strip()}</think>"
                data = self._add_text(
                    data, wrapped_thought_1,
                    need_loss=True, enable_cfg=True,
                    next_token_label=self.im_start,
                    text_type='think'
                )

            # 7. Add final answer
            final_answer = f"<answer>Final Answer: {answer}</answer>"
            data = self._add_text(
                data, final_answer,
                need_loss=True, enable_cfg=True,
                text_type='answer'
            )

            # 8. Assemble gen_smoothap_data if enough views
            if self.enable_gen_smoothap and len(scaled_kp2d_gen) >= 2:
                # Normalize kp3d: compute unified extent across all views
                all_kp3d = np.concatenate(kp3d_gen, axis=0)
                extent = np.linalg.norm(all_kp3d.max(axis=0) - all_kp3d.min(axis=0))
                if extent > 1e-6:
                    kp3d_gen = [k / extent for k in kp3d_gen]

                data['gen_smoothap_data'] = {
                    'num_views': len(scaled_kp2d_gen),
                    'pts2d_list': [torch.from_numpy(k).float() for k in scaled_kp2d_gen],
                    'pts3d_list': [torch.from_numpy(k).float() for k in kp3d_gen],
                    'latent_dims': latent_dims_gen,
                    'local_vae_indices': local_vae_indices,
                }

            return data

        except Exception as e:
            print(f"Error parsing row: {e}")
            traceback.print_exc()
            return {}

    def __iter__(self):
        """
        Iterate over parquet row_groups assigned to this worker.
        """
        file_paths_per_worker, worker_id = self.get_data_paths_per_worker()

        if file_paths_per_worker is None:
            print(f"Warning: No data paths for worker {worker_id}")
            return

        # Handle resume from checkpoint
        if self.data_status is not None:
            global_row_group_start_id = self.data_status[worker_id][0]
            row_start_id = self.data_status[worker_id][1] + 1
        else:
            global_row_group_start_id = 0
            row_start_id = 0

        print(
            f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: "
            f"resuming at global_rg#{global_row_group_start_id}, row#{row_start_id}"
        )

        while True:
            # Iterate through row_groups assigned to this worker
            file_paths_slice = file_paths_per_worker[global_row_group_start_id:]

            for global_rg_idx, (parquet_file_path, row_group_id) in enumerate(
                file_paths_slice, start=global_row_group_start_id
            ):
                try:
                    # Read the row_group
                    fs = init_arrow_pf_fs(parquet_file_path)
                    with fs.open_input_file(parquet_file_path) as f:
                        pf = pq.ParquetFile(f)
                        df = pf.read_row_group(row_group_id).to_pandas()

                        # Skip to resume position if needed
                        if row_start_id > 0:
                            df = df.iloc[row_start_id:]

                        # Process each row
                        for row_idx, row in df.iterrows():
                            try:
                                data = self.parse_row(row)

                                if len(data) == 0:
                                    continue

                                # Check if we have any loss
                                has_loss = any(item['loss'] for item in data['sequence_plan'])
                                if not has_loss:
                                    print('No loss defined, skipped.')
                                    continue

                                data['data_indexes'] = {
                                    "data_indexes": [global_rg_idx, row_idx],
                                    "worker_id": worker_id,
                                    "dataset_name": self.dataset_name,
                                }
                                yield data

                            except Exception as e:
                                print(f"Error processing row {row_idx} in rg#{row_group_id}: {e}")
                                traceback.print_exc()
                                continue

                        # Reset row_start_id after first row_group
                        row_start_id = 0

                except Exception as e:
                    print(f"Error reading row_group {row_group_id} from {parquet_file_path}: {e}")
                    traceback.print_exc()
                    continue

            # Reset for next epoch
            global_row_group_start_id = 0
            row_start_id = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
