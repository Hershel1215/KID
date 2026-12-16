# <img src="assets/logo.svg" width="32" alt="KID icon" style="vertical-align:middle; margin-right:8px;"> KID: Knowledge Inheritance Distillation for Object Detection

![Python 3.8](https://img.shields.io/badge/python-3.8-green.svg) ![PyTorch 1.12.1](https://img.shields.io/badge/pytorch-1.12.1-blue.svg) ![MMDetection 3.0.0rc6](https://img.shields.io/badge/mmdetection-3.0.0rc6-orange.svg)

## Introduction

Combining feature imitation with prediction mimicking is common in knowledge distillation for object detection, but the two objectives often produce conflicting gradients. KID removes the conflict at its source and consists of two parts:

- **Knowledge inheritance.** The student reuses the frozen detection head of the pretrained teacher. Prediction mimicking is no longer needed, and distillation reduces to a single feature-alignment objective.
- **Gradient-Guided Attention Masking (GGAM).** The gradient of the teacher's Objects-of-Interest (OoI) score with respect to its FPN features gives a spatial and channel-wise mask, which focuses feature alignment on foreground semantics.

![Overview of KID](assets/overall_couple1.svg)

## Results

Results on COCO val2017 as reported in the paper (mAP, %).

| Teacher | Student | Teacher mAP | Student mAP | KID mAP | Gain |
|:--|:--|:-:|:-:|:-:|:-:|
| RetinaNet-X101 | RetinaNet-R50 | 41.6 | 37.4 | **41.3** | +3.9 |
| Cascade Mask R-CNN-X101 | Faster R-CNN-R50 | 45.6 | 38.4 | **44.7** | +6.3 |
| RepPoints-X101 | RepPoints-R50 | 44.2 | 38.6 | **42.7** | +4.1 |
| GFocal-R101 | GFocal-R50 | 44.9 | 40.2 | **44.1** | +3.9 |

The student inherits the teacher's head, so its parameter count and speed follow that head. With the Cascade Mask R-CNN teacher, for example, the Faster R-CNN student grows from 42 M to 77 M parameters.

## What is in this repository

| Component | Location |
|:--|:--|
| KID for one-stage detectors | [`mmdet/models/detectors/kid/kid_single.py`](mmdet/models/detectors/kid/kid_single.py) |
| KID for two-stage detectors | [`mmdet/models/detectors/kid/kid_two_stage.py`](mmdet/models/detectors/kid/kid_two_stage.py) |
| GGAM loss | [`mmdet/models/losses/ggam_loss.py`](mmdet/models/losses/ggam_loss.py) |
| Config: GFocal R50 → R18, 1x schedule | [`configs/kid/kid_r18_gflv1_r50_fpn_1x_coco.py`](configs/kid/kid_r18_gflv1_r50_fpn_1x_coco.py) |

Configs for the other teacher-student pairs, the DETR-like detectors and the trained checkpoints are not included yet.

## Installation

Tested versions: Python 3.8, PyTorch 1.12.1, torchvision 0.13.1, MMEngine 0.7.3 and MMCV 2.0.0rc4. The code is based on MMDetection 3.0.0rc6, which is bundled in this repository, so please do not install `mmdet` separately.

```shell
# 1. Environment
conda create --name kid python=3.8 -y
conda activate kid

# 2. PyTorch
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch

# 3. MMEngine and MMCV
pip install -U openmim
mim install "mmengine==0.7.3"
mim install "mmcv==2.0.0rc4"

# 4. KID, run from the root of this repository
pip install -v -e .
```

## Data preparation

Download [COCO 2017](https://cocodataset.org/#download) and arrange it as follows:

```text
data/coco/
├── annotations/
│   ├── instances_train2017.json
│   └── instances_val2017.json
├── train2017/
└── val2017/
```

## Training

Run all commands from the root of the repository. The teacher checkpoint and the ImageNet-pretrained backbone are downloaded automatically.

```shell
# Single GPU
python tools/train.py configs/kid/kid_r18_gflv1_r50_fpn_1x_coco.py

# Multiple GPUs, here 2
bash tools/dist_train.sh configs/kid/kid_r18_gflv1_r50_fpn_1x_coco.py 2
```

The provided config uses 1 image per GPU. The learning rate of 0.01 corresponds to a total batch size of 16 and is scaled automatically to the actual one. To change the batch size, append for example `--cfg-options train_dataloader.batch_size=8`.

The distillation loss is logged as `loss_feat_kd`.

## Evaluation

```shell
# Single GPU
python tools/test.py configs/kid/kid_r18_gflv1_r50_fpn_1x_coco.py ${CHECKPOINT_FILE}

# Multiple GPUs, here 2
bash tools/dist_test.sh configs/kid/kid_r18_gflv1_r50_fpn_1x_coco.py ${CHECKPOINT_FILE} 2
```

## Distilling other detectors

Use `KIDSingle` for one-stage and `KIDTwoStage` for two-stage detectors. The student head must have the same structure as the teacher head, because its weights are copied from the teacher. A two-stage example, saved as `configs/kid/kid_faster-rcnn_r18_r50_fpn_1x_coco.py`:

```python
_base_ = [
    '../_base_/models/faster-rcnn_r50_fpn.py',
    '../_base_/datasets/coco_detection.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]
model = dict(
    type='KIDTwoStage',
    teacher_config='configs/_base_/models/faster-rcnn_r50_fpn.py',
    teacher_ckpt='https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth',  # noqa
    backbone=dict(
        depth=18,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet18')),
    neck=dict(in_channels=[64, 128, 256, 512]),
    kd_cfg=dict(loss_feat_kd=dict(type='GGAMLoss', loss_weight=1.0)))
```

This example shows the required fields and is not a tuned configuration from the paper. If the teacher and student necks have different input channels, a `Neck state_dict mismatch` warning is expected.

## License

KID is released under the [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE) license for non-commercial use only. Any commercial use requires formal permission. The bundled MMDetection code remains under its original [Apache 2.0 license](https://github.com/open-mmlab/mmdetection/blob/main/LICENSE).

## Acknowledgement

This project is built on [MMDetection](https://github.com/open-mmlab/mmdetection). If you use this code, please also cite it:

```bibtex
@article{mmdetection,
  title   = {{MMDetection}: Open MMLab Detection Toolbox and Benchmark},
  author  = {Chen, Kai and Wang, Jiaqi and Pang, Jiangmiao and Cao, Yuhang and
             Xiong, Yu and Li, Xiaoxiao and Sun, Shuyang and Feng, Wansen and
             Liu, Ziwei and Xu, Jiarui and Zhang, Zheng and Cheng, Dazhi and
             Zhu, Chenchen and Cheng, Tianheng and Zhao, Qijie and Li, Buyu and
             Lu, Xin and Zhu, Rui and Wu, Yue and Dai, Jifeng and Wang, Jingdong
             and Shi, Jianping and Ouyang, Wanli and Loy, Chen Change and Lin, Dahua},
  journal = {arXiv preprint arXiv:1906.07155},
  year    = {2019}
}
```
