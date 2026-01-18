# 数据混合配置指南

根据我查看的代码，我现在可以解释如何混合使用多种数据。系统已经支持混合数据，配置方式如下:

## 配置文件结构

配置文件使用 YAML 格式，每个顶层 key 代表一个**数据组**（grouped_dataset），可以包含多个数据源。

### 单数据源示例 (example.yaml)
```yaml
think_trace:
  dataset_names:
  - think_trace_dataset
  jsonl_path_list: ["/dev/shm/data/Zebra-CoT/zebra_cot.jsonl"]
  image_prefix_dir: "/dev/shm/data/Zebra-CoT"
  weight: 1.0
  is_mandatory: true
```

### 多数据源混合示例 (example_co3d.yaml)
```yaml
think_trace:
  dataset_names:
  - think_trace_dataset
  jsonl_path_list:
    - "/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/task1_v3_train_1_after.jsonl"
    - "/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/task3_v3_train_1_after.jsonl"
  image_prefix_dir: "/scratch/by2593/project/SpaCU/interleaved_co3d_umm_v3"
  weight: 1.0
  is_mandatory: true
```

## 混合数据的关键参数

### 1. **同一数据组内混合** (共享 image_prefix_dir)
当多个 JSONL 文件使用**相同的图片路径前缀**时:

```yaml
think_trace:
  dataset_names:
  - think_trace_dataset
  jsonl_path_list:
    - "/path/to/dataset1.jsonl"
    - "/path/to/dataset2.jsonl"
    - "/path/to/dataset3.jsonl"
  num_used_data: [1000, 500, None]  # 分别使用1000、500、全部数据
  image_prefix_dir: "/shared/image/path"  # 所有JSONL共享此路径
  weight: 1.0
  is_mandatory: true
```

### 2. **不同数据组混合** (不同 image_prefix_dir)
当数据源有**不同的图片路径**时，需要创建多个数据组:

```yaml
# 第一个数据组 - CO3D数据
co3d_data:
  dataset_names:
  - think_trace_dataset
  jsonl_path_list:
    - "/path/to/co3d_task1.jsonl"
    - "/path/to/co3d_task3.jsonl"
  image_prefix_dir: "/path/to/co3d_images"
  weight: 0.6
  is_mandatory: true
  image_transform_args:
    image_stride: 16
    max_image_size: 512
    min_image_size: 512

# 第二个数据组 - SMM数据
smm_data:
  dataset_names:
  - block_dataset
  jsonl_path_list:
    - "/path/to/smm_semantic.jsonl"
  image_prefix_dir: "/path/to/smm_images"
  weight: 0.4
  is_mandatory: true
  image_transform_args:
    image_stride: 16
    max_image_size: 512
    min_image_size: 512
```

## 关键参数说明

| 参数 | 说明 |
|------|------|
| `dataset_names` | 数据集类型列表，需在 `DATASET_REGISTRY` 中注册 (data/dataset_info.py:10-17) |
| `jsonl_path_list` | JSONL 文件路径列表，可包含多个文件 |
| `num_used_data` | 每个 JSONL 使用的样本数，`None` 表示全部使用 |
| `image_prefix_dir` | 图片路径前缀，会拼接到 JSONL 中的相对路径前 (data/interleave_datasets/think_trace_dataset.py:55) |
| `weight` | 数据组采样权重，用于控制不同数据组的混合比例 (data/dataset_base.py:98) |
| `is_mandatory` | 是否强制采样该数据组 (data/dataset_base.py:97) |

## 代码处理逻辑

在 `data/dataset_base.py:92-160` 中:
1. 遍历配置文件中的每个数据组
2. 从 `DATASET_INFO` 获取元信息（如果有）
3. 将配置中的 `jsonl_path_list` 和 `image_prefix_dir` 传递给数据集类
4. 根据 `weight` 参数进行加权采样

## 推荐配置方式

如果你的数据有**不同的图片路径**，建议使用**多数据组**方式:

```yaml
# 数据组1
spatial_co3d:
  dataset_names: [think_trace_dataset]
  jsonl_path_list:
    - "/your/co3d/task1.jsonl"
    - "/your/co3d/task3.jsonl"
  image_prefix_dir: "/your/co3d/images"
  num_used_data: None
  weight: 0.5
  is_mandatory: true
  image_transform_args:
    image_stride: 16
    max_image_size: 512
    min_image_size: 512
  vit_image_transform_args:
    image_stride: 14
    max_image_size: 512
    min_image_size: 512

# 数据组2
semantic_blocks:
  dataset_names: [block_dataset]
  jsonl_path_list: ["/your/smm/semantic.jsonl"]
  image_prefix_dir: "/your/smm/images"
  num_used_data: None
  weight: 0.5
  is_mandatory: true
  image_transform_args:
    image_stride: 16
    max_image_size: 512
    min_image_size: 512
  vit_image_transform_args:
    image_stride: 14
    max_image_size: 512
    min_image_size: 512
```

这样系统会按照 `weight` 比例从两个数据组中采样数据进行训练。
