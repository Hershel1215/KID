# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmengine.structures import InstanceData
from mmdet.models.losses.utils import weighted_loss
from functools import partial
from mmdet.models.utils import multi_apply


def norm(feat: torch.Tensor) -> torch.Tensor:
    """Normalize the feature maps to have zero mean and unit variances.

    Args:
        feat (torch.Tensor): The original feature map with shape
            (N, C, H, W).
    """
    assert len(feat.shape) == 4
    N, C, H, W = feat.shape
    feat = feat.permute(1, 0, 2, 3).reshape(C, -1)
    mean = feat.mean(dim=-1, keepdim=True)
    std = feat.std(dim=-1, keepdim=True)
    feat = (feat - mean) / (std + 1e-6)
    return feat.reshape(C, N, H, W).permute(1, 0, 2, 3)


def mse_loss(pred, target, mask=None, denominator=None):
    pred = norm(pred)
    target = norm(target)

    # Mask after normalization: norm() is invariant to per-channel scaling, so
    # masking first would cancel the channel weights.
    if mask is not None:
        pred = mask * pred
        target = mask * target
    
    loss = F.mse_loss(pred, target.detach(), reduction='none') / 2
    
    if denominator is not None:
        loss = loss.sum(dim=(0, 2, 3)) / denominator
    
    return loss.mean()


@MODELS.register_module()
class GGAMLoss(nn.Module):

    def __init__(self, reduction='mean', loss_weight=1.0):
        super(GGAMLoss, self).__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                stu_x,
                tea_x,
                scores,
                avg_factor=None,
                weight=None,
                reduction_override=None) -> torch.Tensor:
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        # retain the gradients of the fpn feature maps
        for f in tea_x:
            f.retain_grad()
        
        # backward the scores to get the gradients
        sum(scores).backward()
        
        gradients = [f.grad.detach_() for f in tea_x]
        
        mask_ch = [F.relu(gradient.mean(dim=(2, 3), keepdim=True)) for gradient in gradients]
        mask_ch = [(mask - mask.min()) / (mask.max() - mask.min()).clamp(min=1e-6) for mask in mask_ch]
        
        mask_sp = [gradient.mean(dim=1, keepdim=True) for gradient in gradients]
        mask_sp = [(mask - mask.min()) / (mask.max() - mask.min()).clamp(min=1e-6) for mask in mask_sp]
        
        mask = [ch * sp for ch, sp in zip(mask_ch, mask_sp)]
        
        # per-level, per-channel normalization factors
        denominator = [m.sum(dim=(0, 2, 3)).clamp(min=1.0) for m in mask]

        loss = [
            self.loss_weight * mse_loss(s, t, m, d)
            for s, t, m, d in zip(stu_x, tea_x, mask, denominator)
        ]
        # loss = self.loss_weight * sum(losses_per_scale)
        
        return loss


# target_layer = ['neck.fpn_convs.4.conv', 'neck.fpn_convs.3.conv','neck.fpn_convs.2.conv','neck.fpn_convs.1.conv','neck.fpn_convs.0.conv']
    
if __name__ == "__main__":
    # load model
    from mmdet.apis import inference_detector, init_detector
    from mmengine.config import Config
    config_name = 'configs/gfl/gfl_r50_fpn_1x_coco.py'
    cfg = Config.fromfile(config_name)
    model = init_detector(cfg,device='cuda')
    model = model.eval()
    
    # init an img randomly
    import numpy as np
    img = np.random.rand(1, 3, 224, 224).astype(np.float32)
    img = torch.from_numpy(img).cuda()
    img_meta = dict(img_shape=(224, 224, 3),
                pad_shape=(224, 224, 3))
    data_sample = DetDataSample(metainfo=img_meta)
    data_sample.set_data({'img': img})
    
    # forward
    fea = model.extract_feat(img)
    
    outs = model.bbox_head(fea)
    
    out = model.bbox_head.predict_by_feat(*outs, batch_img_metas = [img_meta])
    
    print('ok')


