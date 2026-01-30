# CrossPoint QA Dataset
# 用于处理纯 QA 数据（只需要 understanding 模式，无需生成图像）
# 数据格式：
# {
#   "type": "...",
#   "images": ["path1", "path2", ...],
#   "messages": [{"content": "...", "role": "user"}, {"content": "...", "role": "assistant"}]
# }

import json
import os
import traceback
import torch
from PIL import Image, ImageFile, PngImagePlugin

from .interleave_t2i_dataset import InterleavedBaseIterableDataset
from ..data_utils import pil_img2rgb
from ..distributed_iterable_dataset import DistributedIterableDataset


Image.MAX_IMAGE_PIXELS = 200000000
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2 ** 20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte


class CrossPointQAIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):
    """
    Dataset for CrossPoint-378K style QA data.
    
    This dataset is designed for pure QA tasks where:
    - Input: One or more images + a question
    - Output: Text-only answer (no image generation)
    - Mode: Understanding only (no switching between understanding and generation)
    
    Data format:
    {
        "type": "single_spatial_understanding",
        "images": ["path/to/image.jpg"],
        "messages": [
            {"content": "<image>\\nQuestion text", "role": "user"},
            {"content": "Answer text", "role": "assistant"}
        ]
    }
    """
    
    def __init__(
        self, 
        dataset_name, 
        transform, 
        tokenizer, 
        vit_transform,
        json_path_list,  # List of JSON file paths (can be single file)
        data_dir_list,   # Dummy parameter for compatibility
        num_used_data=None,
        local_rank=0, 
        world_size=1, 
        num_workers=8, 
        data_status=None,
        shuffle_lines=True, 
        shuffle_seed=0,
        image_prefix_dir=None,
    ):
        """
        Dataset for CrossPoint-378K style QA data.
        
        Args:
            dataset_name: Name of the dataset
            transform: Transform for VAE images (not used for understanding-only)
            tokenizer: Text tokenizer
            vit_transform: Transform for VIT images
            json_path_list: List of JSON file paths containing the data
            data_dir_list: Dummy parameter for compatibility (not used)
            num_used_data: Number of samples to use. If None or 'None', use all data.
            image_prefix_dir: Absolute path to prepend to relative image paths
            Other args: Standard distributed dataset args
        """
        DistributedIterableDataset.__init__(self, dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform  
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.image_prefix_dir = image_prefix_dir or ""
        
        self.data_samples = self.load_data(
            json_path_list,
            num_used_data, 
            shuffle_lines,
            shuffle_seed,
        )
        self.set_epoch()

    def load_data(self, json_path_list, num_used_data, shuffle_lines, shuffle_seed):
        """Load data from JSON file(s)"""
        all_data = []
        
        # Handle both string and list input
        if isinstance(json_path_list, str):
            json_path_list = [json_path_list]
        
        for json_path in json_path_list:
            with open(json_path, 'r') as f:
                data = json.load(f)
            all_data.extend(data)
        
        if shuffle_lines:
            self.rng.seed(shuffle_seed)
            self.rng.shuffle(all_data)
        
        # Convert 'None' string to None type
        if num_used_data == 'None':
            num_used_data = None

        if num_used_data is not None and int(num_used_data) > 0:
            all_data = all_data[:int(num_used_data)]
        
        return all_data

    def load_image_safely(self, image_path):
        """Load image with path resolution"""
        full_path = os.path.join(self.image_prefix_dir, image_path)
        
        try:
            return pil_img2rgb(Image.open(full_path))
        except Exception as e:
            print(f"Failed to load image {full_path}: {e}")
            return None

    def parse_sample(self, sample):
        """Parse a single sample into the required format"""
        try:
            images_paths = sample.get('images', [])
            messages = sample.get('messages', [])
            
            if not messages or len(messages) < 2:
                print("Invalid message format, skipping")
                return {}
            
            # Extract user question and assistant answer
            user_message = None
            assistant_message = None
            for msg in messages:
                if msg.get('role') == 'user':
                    user_message = msg.get('content', '')
                elif msg.get('role') == 'assistant':
                    assistant_message = msg.get('content', '')
            
            if not user_message or not assistant_message:
                print("Missing user or assistant message, skipping")
                return {}
            
            # Load images
            loaded_images = []
            for img_path in images_paths:
                image = self.load_image_safely(img_path)
                if image is not None:
                    loaded_images.append(image)
                else:
                    print(f"Skipping sample due to missing image: {img_path}")
                    return {}
            
            # Build the sequence
            data = self._init_data()
            
            # Parse the user message - handle <image> tokens
            # Split by <image> and interleave text and images
            text_parts = user_message.split('<image>')
            
            # Count <image> tokens in user message
            num_image_tokens = user_message.count('<image>')
            
            if num_image_tokens != len(loaded_images):
                print(f"Mismatch: {num_image_tokens} <image> tokens but {len(loaded_images)} images provided")
                return {}
            
            # Interleave text and images for the question
            image_idx = 0
            for i, text_part in enumerate(text_parts):
                print(f"[DEBUG] text_part {i}: '{text_part}', stripped: '{text_part.strip()}'")
                # Add text if not empty
                if text_part.strip():
                    data = self._add_text(data, text_part.strip(), need_loss=False, enable_cfg=True)
                    print(f"[DEBUG] After _add_text, sequence_plan: {data.get('sequence_plan', [])}")
                
                # Add image if this is not the last text part
                if i < len(text_parts) - 1 and image_idx < len(loaded_images):
                    # Only VIT for understanding, no VAE generation
                    data = self._add_image(
                        data,
                        loaded_images[image_idx],
                        need_loss=False,  # No generation loss
                        need_vae=False,   # No VAE encoding
                        need_vit=True,    # Only VIT for understanding
                        enable_cfg=True,
                    )
                    print(f"[DEBUG] After _add_image, sequence_plan: {data.get('sequence_plan', [])}")
                    image_idx += 1
            
            # Add assistant answer with loss
            data = self._add_text(data, assistant_message, need_loss=True, enable_cfg=True, text_type='answer')
            
            print(f"[DEBUG] sequence_plan length: {len(data.get('sequence_plan', []))}")
            print(f"[DEBUG] sequence_plan: {data.get('sequence_plan', [])}")
            print(f"[DEBUG] num images: {len(loaded_images)}, num text parts: {len(text_parts)}")
            
            return data
            
        except Exception as e:
            print(f"Error parsing sample: {e}")
            traceback.print_exc()
            return {}

    def __iter__(self):
        # Use the base class method to get worker info
        info = torch.utils.data.get_worker_info()
        if info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = info.id
            num_workers = info.num_workers
        
        # Distribute samples across ranks and workers
        total_workers = self.world_size * num_workers
        my_worker_global_id = self.local_rank * num_workers + worker_id
        
        # Filter samples for this worker
        samples_per_worker = [
            sample for i, sample in enumerate(self.data_samples) 
            if i % total_workers == my_worker_global_id
        ]
        
        # Handle data_status (for resuming)
        if self.data_status is not None and worker_id in self.data_status:
            row_start_id = self.data_status[worker_id] + 1
        else:
            row_start_id = 0

        print(
            f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: "
            f"resuming data at row#{row_start_id}, total samples: {len(samples_per_worker)}"
        )

        while True:
            samples_to_process = samples_per_worker[row_start_id:]
            for row_idx, sample in enumerate(samples_to_process, start=row_start_id):
                try:
                    data = self.parse_sample(sample)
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
                    
                    # 在 yield data 之前添加
                    print(f"[DEBUG] Yielding sample with keys: {data.keys()}")
                    print(f"[DEBUG] sequence_plan: {data.get('sequence_plan', [])}")
                    if 'vit_images' in data:
                        print(f"[DEBUG] vit_images count: {len(data['vit_images'])}")
                    if 'vae_images' in data:
                        print(f"[DEBUG] vae_images count: {len(data['vae_images'])}")
                    
                    yield data

                except Exception as e:
                    print(f"Error processing row {row_idx}: {e}")
                    traceback.print_exc()
                    continue

            row_start_id = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
