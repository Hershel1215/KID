#  <img src="assets/logo.svg" width="32" alt="KID Icon" style="vertical-align:middle; margin-right:8px;"> KID: Knowledge Inheritance Distillation for Detectors

![Python 3.8](https://img.shields.io/badge/python-3.8-g) ![pytorch 1.12.1](https://img.shields.io/badge/pytorch-1.12.0-blue.svg)

## Introduction
Knowledge Distillation (KD) has been validated as an effective model compression technique for learning compact object detectors. Existing state-of-the-art KD methods for object detection focus predominantly on feature imitation at the backbone level, while underutilizing the rich task-specific knowledge embedded in the teacher’s detection head. In this paper, we revisit the KD objective by formulating it as a multi-task learning problem and identify that directly combining prediction mimicking with feature imitation leads to conflicting gradients, where different gradient directions hinder effective knowledge transfer. To mitigate this issue, we propose a *Knowledge Inheritance Distillation* (KID) framework that reuses the pretrained teacher detection head, simplifying the optimization landscape while yielding a tighter generalization error bound. Furthermore, to overcome class imbalance, we introduce a Gradient-Guided Attention Masking strategy, which dynamically ranks foreground regions based on gradient sensitivity and selectively distills foreground semantics, thereby guiding the student to focus on high semantic density knowledge. We conduct extensive experiments across various detectors and backbones, demonstrating that our method effectively transfers discriminative knowledge and achieves state-of-the-art performance (e.g., KID improves the average mAP by 4.5\% compared to the baseline and brings 6.2\% mAP gains for Faster R-CNN student with a powerful CM-RCNN-X101 teacher). Notably, our method also works well when distilling detectors on DETR-like models.

![structure](assets/overall_couple1.svg)

## Get Started

### 1. Prerequisites

**Dependencies**

- Ubuntu >= 20.04
- CUDA >= 11.3
- pytorch==1.12.1
- torchvision=0.13.1
- mmcv==2.0.0rc4
- mmengine==0.7.3

Our implementation based on MMDetection==3.0.0rc6. For more information about installation, please see the [official instructions](https://mmdetection.readthedocs.io/en/3.x/).

**Step 0.** Create Conda Environment

```shell
conda create --name openmmlab python=3.8 -y
conda activate openmmlab
```

**Step 1.** Install [Pytorch](https://pytorch.org)

```shell
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch
```

**Step 2.** Install [MMEngine](https://github.com/open-mmlab/mmengine) and [MMCV](https://github.com/open-mmlab/mmcv) using [MIM](https://github.com/open-mmlab/mim).

```shell
pip install -U openmim
mim install "mmengine==0.7.3"
mim install "mmcv==2.0.0rc4"
```

**Step 3.** Install KID.

```shell
pip install -v -e .
# "-v" means verbose, or more output
# "-e" means installing a project in editable mode,
# thus any local modifications made to the code will take effect without reinstallation.
```

**Step 4.** Prepare dataset follow the [official instructions](https://mmdetection.readthedocs.io/en/3.x/user_guides/dataset_prepare.html).



### 2. Training

**Single GPU**

```shell
python tools/train.py configs/kid/${CONFIG_FILE} [optional arguments]
```

**Multi GPU**

```shell
CUDA_VISIBLE_DEVICES=x,x,x,x python tools/dist_train.sh \
    configs/kid/${CONFIG_FILE} ${GPU_NUM} [optional arguments]


python tools/test.py configs/kid/${CONFIG_FILE} ${CHECKPOINT_FILE}
```

This project is based on the open source codebase [MMDetection](https://github.com/open-mmlab/mmdetection).
```shell
@article{mmdetection,
  title   = {{MMDetection}: Open MMLab Detection Toolbox and Benchmark},
  author  = {Chen, Kai and Wang, Jiaqi and Pang, Jiangmiao and Cao, Yuhang and
             Xiong, Yu and Li, Xiaoxiao and Sun, Shuyang and Feng, Wansen and
             Liu, Ziwei and Xu, Jiarui and Zhang, Zheng and Cheng, Dazhi and
             Zhu, Chenchen and Cheng, Tianheng and Zhao, Qijie and Li, Buyu and
             Lu, Xin and Zhu, Rui and Wu, Yue and Dai, Jifeng and Wang, Jingdong
             and Shi, Jianping and Ouyang, Wanli and Loy, Chen Change and Lin, Dahua},
  journal= {arXiv preprint arXiv:1906.07155},
  year={2019}
}
```

## License

Licensed under a [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/) for Non-commercial use only. Any commercial use should get formal permission first.

## Acknowledgement

This repo is modified from open source object detection codebase [MMDetection](https://github.com/open-mmlab/mmdetection).
