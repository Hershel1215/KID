# Copyright (c) OpenMMLab. All rights reserved.
from pathlib import Path
from typing import Any, List, Optional, Union
from typing import Tuple
import torch
import torch.nn as nn
from mmengine.config import Config
from mmengine.runner import load_checkpoint
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList, OptSampleList
from mmdet.utils import ConfigType, OptConfigType
from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.models.utils import select_single_mlvl
from mmcv.cnn import Scale
import torch.distributed as dist
from mmengine.dist import all_reduce, get_dist_info
from .util import ResSpatialAdapter

@MODELS.register_module()
class KIDSingle(SingleStageDetector):
    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 teacher_config: Union[ConfigType, str, Path],
                 teacher_ckpt: Optional[str] = None,
                 kd_cfg: OptConfigType = None,
                 eval_teacher: bool = True,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptConfigType = None):
        super().__init__(backbone, neck, bbox_head, train_cfg, test_cfg, data_preprocessor, init_cfg)
        
        # Build teacher model
        if isinstance(teacher_config, (str, Path)):
            teacher_config = Config.fromfile(teacher_config)
        self.teacher = MODELS.build(teacher_config['model'])
        if teacher_ckpt is not None:
            load_checkpoint(self.teacher, teacher_ckpt, map_location='cpu')

        self.teacher.eval()
        self.eval_teacher = eval_teacher

        # Build KD loss
        if kd_cfg is not None and 'loss_feat_kd' in kd_cfg:
             self.loss_feat_kd = MODELS.build(kd_cfg['loss_feat_kd'])
        
        self.bbox_head.load_state_dict(self.teacher.bbox_head.state_dict())
        
        in_channels = self.neck.out_channels if hasattr(self.neck, 'out_channels') else 256
        
        self.feat_adapter = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0,bias=False),
                nn.BatchNorm2d(in_channels),
            ) for _ in range(5)
        ])
        
        
        for param in self.bbox_head.parameters():
            param.requires_grad = False
        
        for m in self.bbox_head.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.SyncBatchNorm)):
                m.weight.requires_grad = True
                m.bias.requires_grad = True
                m.train()

            elif isinstance(m, Scale):
                m.scale.requires_grad = True

        rank, _ = get_dist_info()
        if rank == 0:
            learnable_params = [
                name for name, param in self.bbox_head.named_parameters()
                if param.requires_grad
            ]
            if learnable_params:
                joined = ", ".join(learnable_params)
                print(f"[KIDSingle] Learnable student head params: {joined}")
            else:
                print("[KIDSingle] No learnable parameters found in student head.")

    def init_weights(self):
        super().init_weights()
        print("[KIDSingle] Overwriting Student weights with Teacher weights...")
        
        try:
            self.neck.load_state_dict(self.teacher.neck.state_dict())
        except RuntimeError as e:
            print("  [Warning] Neck state_dict mismatch,  Continuing with random initialization...")
            
        self.bbox_head.load_state_dict(self.teacher.bbox_head.state_dict())
                              
    def train(self, mode: bool = True) -> None:
        """Set the same train mode for teacher and student model."""
        if self.eval_teacher:
            self.teacher.train(False)
        else:
            self.teacher.train(mode)
        super().train(mode)
        self.bbox_head.train(mode)

    def __setattr__(self, name: str, value: Any) -> None:
        """Set attribute, i.e. self.name = value

        This reloading prevent the teacher model from being registered as a
        nn.Module. The teacher module is registered as a plain object, so that
        the teacher parameters will not show up when calling
        ``self.parameters``, ``self.modules``, ``self.children`` methods.
        """
        if name == 'teacher':
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    def cuda(self, device: Optional[str] = None) -> nn.Module:
        """Since teacher is registered as a plain object, it is necessary to
        put the teacher model to cuda when calling ``cuda`` function."""
        self.teacher.cuda(device=device)
        return super().cuda(device=device)

    def to(self, device: Optional[str] = None) -> nn.Module:
        """Since teacher is registered as a plain object, it is necessary to
        put the teacher model to other device when calling ``to`` function."""
        self.teacher.to(device=device)
        return super().to(device=device)

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances'. And the ``pred_instances`` usually
            contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        x = self.extract_feat(batch_inputs)
        # Apply adapter
        x = [adapter(fea) for fea, adapter in zip(x, self.feat_adapter)]
        
        results_list = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

         Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            tuple[list]: A tuple of features from ``bbox_head`` forward.
        """
        x = self.extract_feat(batch_inputs)
        # Apply adapter
        x = [adapter(fea) for fea, adapter in zip(x, self.feat_adapter)]
        
        results = self.bbox_head.forward(x)
        return results

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> dict:
        """Calculate losses from a batch of inputs and data samples."""
        
        # Student forward
        stu_x = self.extract_feat(batch_inputs)
        stu_x = [adapter(fea) for fea, adapter in zip(stu_x, self.feat_adapter)]
        tea_x = self.teacher.extract_feat(batch_inputs)
        # print(tea_x[0].requires_grad, stu_x[0].requires_grad)
        
        losses = self.bbox_head.loss(stu_x, batch_data_samples)
            
        # Calculate KD loss (GGAM)
        # GGAM loss typically requires teacher scores/predictions as guidance
        # result_list = self.get_scores(tea_x, batch_data_samples, rescale=True)
        # scores = [result.scores.sum() for result in result_list] # Assuming result is InstanceData with scores

        scores = self.get_scores_ada(tea_x, alpha=1.0)
        losses_feat_kd = self.loss_feat_kd(stu_x, tea_x, scores, batch_inputs=batch_inputs, batch_data_samples=batch_data_samples)
        
        
        # clean the gradients of teacher model (param and feature)
        self.teacher.zero_grad(set_to_none=True)
        for f in tea_x:
            f.grad.zero_()
        
        # losses.update(loss_feat_kd=losses_feat_kd)
        losses.update(loss_l1=losses_feat_kd[0])
        losses.update(loss_pearson=losses_feat_kd[1])
        
        return losses
    
    def get_scores(self, x, batch_data_samples, rescale=False):
        """Get scores of the model."""
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]
        outs = self.teacher.bbox_head(x)
        
        cls_scores, bbox_preds, score_factors = outs if len(outs) == 3 else (*outs, None)
        
        if score_factors is None:
            with_score_factors = False
        else:
            with_score_factors = True

        num_levels = len(cls_scores)
        featmap_sizes = [cls_scores[i].shape[-2:] for i in range(num_levels)]
        mlvl_priors = self.teacher.bbox_head.prior_generator.grid_priors(
            featmap_sizes,
            dtype=cls_scores[0].dtype,
            device=cls_scores[0].device)

        result_list = []

        for img_id in range(len(batch_img_metas)):
            img_meta = batch_img_metas[img_id]
            cls_score_list = select_single_mlvl(
                cls_scores, img_id, detach=False)
            bbox_pred_list = select_single_mlvl(
                bbox_preds, img_id, detach=False)
            if with_score_factors:
                score_factor_list = select_single_mlvl(
                    score_factors, img_id, detach=False)
            else:
                score_factor_list = [None for _ in range(num_levels)]

            results = self.teacher.bbox_head._predict_by_feat_single(
                cls_score_list=cls_score_list,
                bbox_pred_list=bbox_pred_list,
                score_factor_list=score_factor_list,
                mlvl_priors=mlvl_priors,
                img_meta=img_meta,
                cfg=None,
                rescale=rescale,
                with_nms=True)
            result_list.append(results)
        return result_list

    def get_scores_ada(self, x, alpha=1.0):
        """
        Calculate Adaptive OoI scores based on statistical thresholding.
        Returns a list of scalar tensors (one per image).
        """
        # 1. Get Teacher Predictions
        outs = self.teacher.bbox_head(x)
        # Handle different return formats of bbox_head
        if len(outs) == 3:
            cls_scores, _, score_factors = outs
        else:
            cls_scores, _ = outs
            score_factors = [None] * len(cls_scores)

        batch_size = cls_scores[0].shape[0]
        ooi_scores = []

        # 2. Process per image to be statistically correct per scene
        for img_id in range(batch_size):
            img_ooi_score = 0.0
            
            for lvl, (cls_score, score_factor) in enumerate(zip(cls_scores, score_factors)):
                # cls_score: (N, C, H, W) -> Single Image: (C, H, W)
                
                # a. Construct Raw Confidence Map S^l
                per_img_cls = cls_score[img_id].sigmoid() # (C, H, W)
                per_img_s_l = per_img_cls.max(dim=0)[0]   # (H, W) - Max over classes
                
                if score_factor is not None:
                    per_img_qual = score_factor[img_id].sigmoid() # (H, W) or (1, H, W)
                    if per_img_qual.dim() > 2:
                        per_img_qual = per_img_qual.squeeze(0)
                    per_img_s_l = per_img_s_l * per_img_qual

                # b. Calculate Statistics (mu, sigma)
                # Detach for threshold calculation to treat selection as a hard gate
                s_flat = per_img_s_l.detach().flatten()
                mu = s_flat.mean()
                sigma = s_flat.std()
                
                # c. Dynamic Threshold
                theta = mu + alpha * sigma
                
                # d. Apply Threshold & Sum
                # Indicator function I(S > theta)
                mask = (per_img_s_l > theta).float() 
                
                # Accumulate weighted scores
                # S^OoI += Sum( S * Mask )
                img_ooi_score += (per_img_s_l * mask).sum()
            
            ooi_scores.append(img_ooi_score)
            
        return ooi_scores
