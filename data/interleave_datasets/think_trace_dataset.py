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
from ..parquet_utils import init_arrow_pf_fs


Image.MAX_IMAGE_PIXELS = 200000000
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2 ** 20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte


class ThinkTraceJSONLIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):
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
            Other args: Standard distributed dataset args
        """
        DistributedIterableDataset.__init__(self, dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform  
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.image_prefix_dir = image_prefix_dir or ""
        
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

    def load_image_safely(self, data_item, image_key):
        """Load image with null checking and path resolution"""
        if image_key not in data_item or data_item[image_key] is None:
            return None
        
        image_path = data_item[image_key]
        full_path = os.path.join(self.image_prefix_dir, image_path)
        
        try:
            return pil_img2rgb(Image.open(full_path))
        except Exception as e:
            print(f"Failed to load image {full_path}: {e}")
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
                # Add image with both VAE and VIT processing for full capability
                data = self._add_image(
                    data,
                    loaded_images[i],
                    need_loss=True,  # VAE generation loss
                    need_vae=True,   # VAE conditioning
                    need_vit=True,   # VIT understanding
                    enable_cfg=True,
                )

        # 5. Add final answer
        data = self._add_text(data, final_answer, need_loss=True, enable_cfg=True, text_type='answer')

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


class ThinkTraceParquetIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):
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
            Other args: Standard distributed dataset args
        """
        DistributedIterableDataset.__init__(self, dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.shuffle_seed = shuffle_seed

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
            if reasoning_image is not None:
                data = self._add_image(
                    data, reasoning_image,
                    need_loss=True,   # VAE generation loss
                    need_vae=True,    # VAE conditioning
                    need_vit=True,    # VIT understanding
                    enable_cfg=True,
                )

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
