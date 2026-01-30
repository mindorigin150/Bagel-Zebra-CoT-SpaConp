# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from .interleave_datasets import UnifiedEditIterableDataset
from .t2i_dataset import T2IIterableDataset
from .vlm_dataset import SftJSONLIterableDataset
from .interleave_datasets.think_trace_dataset import ThinkTraceJSONLIterableDataset
from .interleave_datasets.interleaved_qa_dataset import InterleavedQAIterableDataset


DATASET_REGISTRY = {
    't2i_pretrain': T2IIterableDataset,
    'vlm_sft': SftJSONLIterableDataset,
    'unified_edit': UnifiedEditIterableDataset,
    'think_trace': ThinkTraceJSONLIterableDataset,
    'block_dataset': ThinkTraceJSONLIterableDataset,
    'block_dataset_random': ThinkTraceJSONLIterableDataset,
    'interleaved_qa': InterleavedQAIterableDataset,
}


DATASET_INFO = {
    'think_trace': {
        'think_trace_dataset': {
            'data_dir': "/scratch/by2593/interleaved-umm",
            # 'jsonl_path': '/scratch/by2593/project/SpaCU/',
            # 'image_prefix_dir': '/scratch/by2593/project/SpaCU/restored_data2',  # Base path for relative image paths
            # 'num_total_samples': 100,
        },
        'co3d_cot_dataset_v4': {
            'data_dir': '/scratch/by2593/interleaved-umm',
        }
    },
    'vlm_sft': {
        'co3d_qa_dataset_v4': {
            'data_dir': '/scratch/by2593/interleaved-umm'
        }
    },
    'interleaved_qa': {
        'crosspoint_378k': {
            'data_dir': "/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/CrossPoint-378K/CrossPoint-378K",
            'json_path': "/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/CrossPoint-378K/CrossPoint-378K/CrossPoint-378K.json",
            # image paths in JSON are like "CrossPoint-378K/image/xxx", so prefix should be one level up
            'image_prefix_dir': "/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/CrossPoint-378K",
        },
    },

}
