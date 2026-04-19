### 数据路径说明
- 原始数据： /data1/interleaved-umm/original/category/sequence
    - 其中 category 是 object category, sequence 是 instance id
    - 每个 sequence 下有 images, masks, depth 和 camera_poses.npz, 以及一些其他内容
    - sequence 下的 camera_poses.npz 是我用 SOTA 模型推理得到的， category 下会有 sequence_annotations.json, frame_annotations.json，他们是数据集原本就有的；不过我不确定原本的信息是否完整


### 任务
1. 统计原始数据的 category 数量，以及各自的 sequence 数量，将统计结果记录在该数据集根目录下，并绘制饼状图之类的直观呈现；
2. 每个 category 挑选 100 个 sequence ，我要 images, masks, depth  以及原本的 frame_annotations.json 和 sequence_annotations.json 作为首选的相机参数来源， camera_poses.npz 作为备用
    - 并不是 100 个 sequence 的所有东西都复制过来，而是除了上面提到的内容之外都不要，比如 tracks.pt 之类的
    - 每个 sequence 并非 202 个 frame 都要，而是只要一个 subset ， pick 出8个 frame 即可，它们之间相距大概在 45 °左右；注意相机有三个旋转参数以及位移等，我这里指的45的°意思是，相机总的来说是围绕水平面上中心的一个物体旋转的，围绕它旋转的角度是大概在 45°，至于如何判断就看你怎么就 measure 了；
    - 写脚本来完成这个事情
    - 按照 8:1:1 分成 train, val 和 test 三个 split
    - 最终输出目录： datasets/original
3. 在挑选完数据后，我还需要一份只留下物体的数据，即使用 mask 将 background mask 成纯黑色，然后只保留中心物体
    - 其实就是上面完成后直接用 mask + image 就行了
    - 结果保存在 object_only 下，跟 images 同级
4. 在上面这一步做完后，同样统计这里的输出数据分布，并画饼状图可视化之类的


### 要求
- 以 experiments/probe 为你目前的项目目录
- 输出结构示例：
    ```text
    experiments/probe/
    └── datasets/
        ├── co3d/
        │   ├── split_metadata.json
        │   ├── train/
        │   │   ├── <category_1>/
        │   │   │   ├── frame_annotations.json
        │   │   │   ├── sequence_annotations.json
        │   │   │   ├── <sequence_id_1>/
        │   │   │   │   ├── images/
        │   │   │   │   │   ├── frame000001.jpg
        │   │   │   │   │   ├── frame000026.jpg
        │   │   │   │   │   ├── ...
        │   │   │   │   ├── masks/
        │   │   │   │   │   ├── frame000001.jpg
        │   │   │   │   │   ├── frame000026.jpg
        │   │   │   │   │   └── ...
        │   │   │   │   ├── depth/
        │   │   │   │   │   ├── frame000001.png
        │   │   │   │   │   ├── frame000026.png
        │   │   │   │   │   └── ...
        │   │   │   │   ├── object_only/
        │   │   │   │   │   ├── frame000001.png
        │   │   │   │   │   ├── frame000026.png
        │   │   │   │   │   └── ...
        │   │   │   │   ├── camera_poses.npz
        │   │   │   │   └── selected_frames.json
        │   │   │   └── ...
        │   │   └── ...
        │   ├── val/
        │   │   └── ...
        │   ├── test/
        │   │   └── ...
        │   └── assets/
        │       └── ...
        └── ...

    ```
- 代码直接写在项目目录下，并且规范组织，比如如果是脚本就放在 scripts 下，以此类推等