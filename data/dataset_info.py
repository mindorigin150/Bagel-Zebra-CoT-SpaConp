# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from .interleave_datasets import UnifiedEditIterableDataset
from .t2i_dataset import T2IIterableDataset
from .vlm_dataset import SftJSONLIterableDataset
from .interleave_datasets.think_trace_dataset import ThinkTraceJSONLIterableDataset, ThinkTraceParquetIterableDataset
from .interleave_datasets.crosspoint_qa_dataset import CrossPointQAIterableDataset
from .interleave_datasets.co3d_qa_dataset import CO3DQAJSONLIterableDataset
from .interleave_datasets.co3d_cot_dataset import CO3DTextCoTJSONLIterableDataset
from .interleave_datasets.mindcube_cot_dataset import MindCubeTextCoTJSONLIterableDataset
from .interleave_datasets.objaverse_corr_dataset import ObjaverseCorrIterableDataset
from .interleave_datasets.objaverse_gen_corr_dataset import ObjaverseGenCorrIterableDataset
from .interleave_datasets.objaverse_cond_gen_dataset import ObjaverseCondGenIterableDataset


DATASET_REGISTRY = {
    't2i_pretrain': T2IIterableDataset,
    'vlm_sft': SftJSONLIterableDataset,
    'unified_edit': UnifiedEditIterableDataset,
    'think_trace': ThinkTraceJSONLIterableDataset,
    'think_trace_parquet': ThinkTraceParquetIterableDataset,
    'block_dataset': ThinkTraceJSONLIterableDataset,
    'block_dataset_random': ThinkTraceJSONLIterableDataset,
    'crosspoint_qa': CrossPointQAIterableDataset,
    'co3d_qa_jsonl': CO3DQAJSONLIterableDataset,
    'co3d_text_cot_jsonl': CO3DTextCoTJSONLIterableDataset,
    'mindcube_text_cot_jsonl': MindCubeTextCoTJSONLIterableDataset,
    'objaverse_corr': ObjaverseCorrIterableDataset,
    'objaverse_gen_corr': ObjaverseGenCorrIterableDataset,
    'objaverse_cond_gen': ObjaverseCondGenIterableDataset,
}


DATASET_INFO = {
    'think_trace': {
        'co3d_interleaved_cot_dataset_v5': {
            'data_dir': '/data2/interleaved-umm',
        },
        'co3d_interleaved_cot_dataset_v5.1': {
            'data_dir': '/data2/interleaved-umm',
        }
    },
    'co3d_qa_jsonl': {
        'co3d_qa_dataset_v5': {
            'data_dir': '/data2/interleaved-umm'
        },
        'co3d_qa_dataset_v5.1': {
            'data_dir': '/data2/interleaved-umm',
        }
    },
    'co3d_text_cot_jsonl': {
        'co3d_text_cot_v5.1': {
            'data_dir': '/data2/interleaved-umm',
        },
    },
    'mindcube_text_cot_jsonl': {
        'mindcube_text_cot_v6': {
            'data_dir': '/root/ybq/Spatial-Consistency-Bench/MindCube'
        }
    },
    'crosspoint_qa': {
        'crosspoint_378k': {
            'data_dir': "/data1/Bagel-Zebra-CoT-SpaConp/datasets/CrossPoint-378K/CrossPoint-378K",
            'json_path': "/data2/Bagel-Zebra-CoT-SpaConp/datasets/CrossPoint-378K/CrossPoint-378K/CrossPoint-378K.json",
            # image paths in JSON are like "CrossPoint-378K/image/xxx", so prefix should be one level up
            'image_prefix_dir': "/data1/Bagel-Zebra-CoT-SpaConp/datasets/CrossPoint-378K",
        },
    },
    'objaverse_corr': {
        'objaverse_10k': {
            'data_dir': '/data1/Bagel-Zebra-CoT-SpaConp/reference/3DCorrEnhance/data/objaverse_renderings',
        },
    },
    'objaverse_gen_corr': {
        'objaverse_10k': {
            'data_dir': '/data1/Bagel-Zebra-CoT-SpaConp/reference/3DCorrEnhance/data/objaverse_renderings',
        },
    },
    'objaverse_cond_gen': {
        'objaverse_10k': {
            'data_dir': '/data1/Bagel-Zebra-CoT-SpaConp/reference/3DCorrEnhance/data/objaverse_renderings',
        },
        'objaverse_100k': {
            'data_dir': '/data1/Bagel-Zebra-CoT-SpaConp/reference/3DCorrEnhance/data/objaverse_renderings',
        },
    },
    # ------------------------------------------------------------------
    # v9.5 replay sources (15% total, 生成:理解 = 4:1)
    # Built via tools/build_{t2i2m,seed_edit,llava_ov_jsonl}_parquet.py
    # ------------------------------------------------------------------
    'unified_edit': {
        'seed_edit': {
            'data_dir': '/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/replay_processed/seed_edit',
            'parquet_info_path': '/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/replay_processed/seed_edit/parquet_info.json',
        },
    },
    'vlm_sft': {
        'llava_ov_si': {
            'data_dir': '/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/replay_processed/llava_ov_si/images',
            'jsonl_path': '/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/replay_processed/llava_ov_si/llava_ov_si.jsonl',
        },
    },
    't2i_pretrain': {
        'text_to_image_2m': {
            'data_dir': '/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/replay_processed/text_to_image_2m',
        },
    },
}
