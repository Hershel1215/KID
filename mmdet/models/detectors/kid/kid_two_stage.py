# Copyright (c) OpenMMLab. All rights reserved.
import copy
from pathlib import Path
from typing import Any, List, Optional, Union, Tuple

import torch
import torch.nn as nn
from mmengine.config import Config
from mmengine.runner import load_checkpoint
from torch import Tensor
import torch.distributed as dist
from mmengine.dist import all_reduce, get_dist_info

from mmdet.registry import MODELS
from mmdet.structures import SampleList, OptSampleList
from mmdet.utils import ConfigType, OptConfigType
from mmdet.models.detectors.two_stage import TwoStageDetector

@MODELS.register_module()
class KIDTwoStage(TwoStageDetector):
    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 rpn_head: OptConfigType = None,
                 roi_head: OptConfigType = None,
                 teacher_config: Union[ConfigType, str, Path] = None,
                 teacher_ckpt: Optional[str] = None,
                 kd_cfg: OptConfigType = None,
                 eval_teacher: bool = True,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptConfigType = None):
        super().__init__(backbone, neck, rpn_head, roi_head, train_cfg, test_cfg, data_preprocessor, init_cfg)

        # Build teacher model
        if isinstance(teacher_config, (str, Path)):
            teacher_config = Config.fromfile(teacher_config)
        self.teacher = MODELS.build(teacher_config['model'])
        if teacher_ckpt is not None:
            load_checkpoint(self.teacher, teacher_ckpt, map_location='cpu')

        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.eval_teacher = eval_teacher

        # Build KD loss
        if kd_cfg is not None and 'loss_feat_kd' in kd_cfg:
             self.loss_feat_kd = MODELS.build(kd_cfg['loss_feat_kd'])

        # Initialize Student Neck and Heads from Teacher
        if self.with_neck:
            self.neck.load_state_dict(self.teacher.neck.state_dict())
        
        if self.with_rpn:
            self.rpn_head.load_state_dict(self.teacher.rpn_head.state_dict())
            for param in self.rpn_head.parameters():
                param.requires_grad = False
        
        if self.with_roi_head:
            self.roi_head.load_state_dict(self.teacher.roi_head.state_dict())
            for param in self.roi_head.parameters():
                param.requires_grad = False

        # Unfreeze Norm layers in RPN and RoI Head
        for head in [self.rpn_head, self.roi_head]:
            if head is not None:
                for m in head.modules():
                    if isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.SyncBatchNorm)):
                        m.weight.requires_grad = True
                        m.bias.requires_grad = True
                        m.train()

        # Build Feature Adapter
        in_channels = self.neck.out_channels if hasattr(self.neck, 'out_channels') else 256
        self.feat_adapter = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(in_channels),
            ) for _ in range(5) # Assuming FPN has 5 levels
        ])

    def init_weights(self):
        super().init_weights()
        print("[KIDTwoStage] Overwriting Student weights with Teacher weights...")
        
        if self.with_neck:
            try:
                self.neck.load_state_dict(self.teacher.neck.state_dict())
            except RuntimeError:
                print("  [Warning] Neck state_dict mismatch, Continuing with random initialization...")
            
        if self.with_rpn:
            self.rpn_head.load_state_dict(self.teacher.rpn_head.state_dict())
        
        if self.with_roi_head:
            self.roi_head.load_state_dict(self.teacher.roi_head.state_dict())
        
        for m in self.feat_adapter.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight) 
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def train(self, mode: bool = True) -> None:
        """Set the same train mode for teacher and student model."""
        if self.eval_teacher:
            self.teacher.train(False)
        else:
            self.teacher.train(mode)
        super().train(mode)
        # Ensure heads are in correct mode (though we froze params, BN might need train)
        if self.with_rpn:
            self.rpn_head.train(mode)
        if self.with_roi_head:
            self.roi_head.train(mode)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == 'teacher':
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    def cuda(self, device: Optional[str] = None) -> nn.Module:
        self.teacher.cuda(device=device)
        return super().cuda(device=device)

    def to(self, device: Optional[str] = None) -> nn.Module:
        self.teacher.to(device=device)
        return super().to(device=device)

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features from images."""
        x = super().extract_feat(batch_inputs)
        return x

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> dict:
        # Student forward
        stu_x = self.extract_feat(batch_inputs)
        # Apply adapter
        stu_x_adapted = [adapter(fea) for fea, adapter in zip(stu_x, self.feat_adapter)]
        
        losses = dict()
        
        # RPN forward and loss
        if self.with_rpn:
            proposal_cfg = self.train_cfg.get('rpn_proposal',
                                              self.test_cfg.rpn)
            rpn_data_samples = copy.deepcopy(batch_data_samples)
            # set cat_id of gt_labels to 0 in RPN
            for data_sample in rpn_data_samples:
                data_sample.gt_instances.labels = \
                    torch.zeros_like(data_sample.gt_instances.labels)

            rpn_losses, rpn_results_list = self.rpn_head.loss_and_predict(
                stu_x_adapted, rpn_data_samples, proposal_cfg=proposal_cfg)
            # avoid get same name with roi_head loss
            keys = rpn_losses.keys()
            for key in keys:
                if key.startswith('loss'):
                    losses[f'rpn_{key}'] = rpn_losses[key]
        else:
            rpn_results_list = []

        # RoI loss
        if self.with_roi_head:
            roi_losses = self.roi_head.loss(stu_x_adapted, rpn_results_list,
                                            batch_data_samples)
            losses.update(roi_losses)

        # Teacher forward
        with torch.no_grad():
            tea_x = self.teacher.extract_feat(batch_inputs)
            
            # Manual teacher inference to get scores for GGAM
            if self.teacher.with_rpn:
                 teacher_rpn_results_list = self.teacher.rpn_head.predict(tea_x, batch_data_samples, rescale=False)
            else:
                 teacher_rpn_results_list = [data_sample.proposals for data_sample in batch_data_samples]
            
            teacher_results = self.teacher.roi_head.predict(tea_x, teacher_rpn_results_list, batch_data_samples, rescale=True)
            
            scores = [result.scores.sum() for result in teacher_results]

        losses_feat_kd = self.loss_feat_kd(stu_x_adapted, tea_x, scores, batch_inputs=batch_inputs, batch_data_samples=batch_data_samples)
        
        # clean the gradients of teacher model
        self.teacher.zero_grad(set_to_none=True)
        for f in tea_x:
            f.grad.zero_()

        losses.update(loss_feat_kd=losses_feat_kd)

        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        x = self.extract_feat(batch_inputs)
        # Apply adapter
        x = [adapter(fea) for fea, adapter in zip(x, self.feat_adapter)]
        
        # If we need to override the standard predict, we can copy from TwoStageDetector but use adapted x
        # However, TwoStageDetector.predict calls self.rpn_head.predict and self.roi_head.predict
        # We can't easily inject x into super().predict because it calls extract_feat internally.
        # So we must reimplement predict here.
        
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]

        if self.with_rpn:
            rpn_results_list = self.rpn_head.predict(
                x, batch_data_samples, rescale=False)
        else:
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]

        results_list = self.roi_head.predict(
            x, rpn_results_list, batch_data_samples, rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        x = self.extract_feat(batch_inputs)
        # Apply adapter
        x = [adapter(fea) for fea, adapter in zip(x, self.feat_adapter)]
        
        # Similar to predict, we need to handle the flow manually if we want to use adapted x
        # But _forward in TwoStageDetector usually returns losses or something else? 
        # Actually _forward in BaseDetector returns tuple of Tensors (features or results).
        # In TwoStageDetector, _forward is not implemented, it uses BaseDetector's which raises NotImplementedError?
        # No, TwoStageDetector inherits from Detector which inherits from BaseDetector.
        # Let's check TwoStageDetector._forward implementation in mmdet.
        # It usually returns rpn_results or roi_results.
        # For safety, let's implement a basic one that returns ROI results.
        
        if self.with_rpn:
            rpn_results_list = self.rpn_head.predict(
                x, batch_data_samples, rescale=False)
        else:
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]

        results = self.roi_head.forward(x, rpn_results_list, batch_data_samples)
        return results

    def align_adapter_stats(self, data_loader, max_batches=50):
        """
        [Fixed for DDP] Align Adapter BN stats using global statistics across all ranks.
        """
        rank, world_size = get_dist_info()
        if rank == 0:
            print(f"\n[Alignment] Starting BN Moment Matching ({max_batches} batches) on {world_size} ranks...")
        
        device = next(self.parameters()).device
        
        tea_stats = {l: {'sum': 0, 'sq_sum': 0, 'count': 0} for l in range(5)}
        stu_stats = {l: {'sum': 0, 'sq_sum': 0, 'count': 0} for l in range(5)}
        
        self.eval()
        
        with torch.no_grad():
            for i, data in enumerate(data_loader):
                if i >= max_batches: break
                
                data = self.data_preprocessor(data, training=True)
                inputs = data['inputs']

                tea_feats = self.teacher.extract_feat(inputs)
                raw_stu_feats = self.extract_feat(inputs)
                conv_stu_feats = [self.feat_adapter[l][0](f) for l, f in enumerate(raw_stu_feats)]

                for lvl in range(5):
                    t_f = tea_feats[lvl]
                    s_f = conv_stu_feats[lvl]
                    
                    tea_stats[lvl]['sum'] += t_f.sum(dim=(0, 2, 3))
                    tea_stats[lvl]['sq_sum'] += (t_f ** 2).sum(dim=(0, 2, 3))
                    tea_stats[lvl]['count'] += (t_f.shape[0] * t_f.shape[2] * t_f.shape[3])
                    
                    stu_stats[lvl]['sum'] += s_f.sum(dim=(0, 2, 3))
                    stu_stats[lvl]['sq_sum'] += (s_f ** 2).sum(dim=(0, 2, 3))
                    stu_stats[lvl]['count'] += (s_f.shape[0] * s_f.shape[2] * s_f.shape[3])

        if rank == 0:
            print("[Alignment] Synchronizing stats across all ranks (AllReduce)...")

        for lvl in range(5):
            def to_tensor(val):
                if isinstance(val, (int, float)):
                    return torch.tensor([val], device=device, dtype=torch.float32)
                return val.clone().detach()

            t_count_t = to_tensor(tea_stats[lvl]['count'])
            s_count_t = to_tensor(stu_stats[lvl]['count'])
            
            t_sum_t = tea_stats[lvl]['sum']
            t_sq_sum_t = tea_stats[lvl]['sq_sum']
            s_sum_t = stu_stats[lvl]['sum']
            s_sq_sum_t = stu_stats[lvl]['sq_sum']

            all_reduce(t_count_t, op='sum')
            all_reduce(s_count_t, op='sum')
            all_reduce(t_sum_t, op='sum')
            all_reduce(t_sq_sum_t, op='sum')
            all_reduce(s_sum_t, op='sum')
            all_reduce(s_sq_sum_t, op='sum')

            global_t_count = t_count_t.item() 
            t_mean = t_sum_t / global_t_count
            t_var = (t_sq_sum_t / global_t_count) - (t_mean ** 2)
            t_std = torch.sqrt(torch.clamp(t_var, min=1e-6))

            global_s_count = s_count_t.item()
            s_mean = s_sum_t / global_s_count
            s_var = (s_sq_sum_t / global_s_count) - (s_mean ** 2)
            s_std = torch.sqrt(torch.clamp(s_var, min=1e-6))

            bn_layer = self.feat_adapter[lvl][1]
            if isinstance(bn_layer, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                bn_layer.weight.data.copy_(t_std)
                bn_layer.bias.data.copy_(t_mean)
                bn_layer.running_mean.data.copy_(s_mean)
                bn_layer.running_var.data.copy_(s_var)
                
                if rank == 0:
                    print(f"  Level P{lvl+3}: Aligned (Global). \n    gamma: {t_std.mean():.3f}, beta: {t_mean.mean():.3f}")

        if dist.is_initialized():
            dist.barrier()
            
        if rank == 0:
            print("[Alignment] Calibration Completed. Student is ready.\n")
        self.train()
