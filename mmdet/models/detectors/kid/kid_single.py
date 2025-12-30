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
            
        # 加载 Head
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
        result_list = self.get_scores(tea_x, batch_data_samples, rescale=True)
        scores = [result.scores.sum() for result in result_list] # Assuming result is InstanceData with scores

        losses_feat_kd = self.loss_feat_kd(stu_x, tea_x, scores, batch_inputs=batch_inputs, batch_data_samples=batch_data_samples)
        
        
        # clean the gradients of teacher model (param and feature)
        self.teacher.zero_grad(set_to_none=True)
        for f in tea_x:
            f.grad.zero_()
        
        # losses.update(loss_feat_kd=losses_feat_kd)
        losses.update(loss_l1=losses_feat_kd[0])
        losses.update(loss_pearson=losses_feat_kd[1])
        
        return losses

    def diagnose_logits(self, batch_inputs):
        """
        在训练开始前运行一次，检查 Head 输出的置信度是否正常。
        """
        print("\n[Diagnose] Running Logits Check...")
        self.eval() # 暂时切到 eval 避免 BN 更新
        with torch.no_grad():
            # 1. 准备特征
            stu_x = self.extract_feat(batch_inputs)
            stu_x_adapted = [adapter(fea) for fea, adapter in zip(stu_x, self.feat_adapter)]
            tea_x = self.teacher.extract_feat(batch_inputs)
            
            def check_scores(cls_scores, tag):
                print(f"  >> Checking {tag}...")
                for i, score in enumerate(cls_scores):
                    prob = score.sigmoid()
                    max_prob = prob.max().item()
                    mean_prob = prob.mean().item()
                    min_logit = score.min().item()
                    max_logit = score.max().item()
                    
                    print(f"    Level P{i+3}: Max Prob={max_prob:.6f}, Mean Prob={mean_prob:.6f} | Logit Range: [{min_logit:.2f}, {max_logit:.2f}]")
                    
                    if max_prob < 0.05:
                        print(f"      [WARNING] Level P{i+3} Max Probability is extremely low (< 0.05).")

            # 2. 检查 Student 分支 (Student Feat -> Adapter -> Student Head)
            stu_outs = self.bbox_head(stu_x_adapted)
            check_scores(stu_outs[0], "Student Branch (Stu Feat -> Adapter -> Stu Head)")

            # 3. 检查 Cross 分支 (Teacher Feat -> Student Head)
            #    理论上 Student Head 复用了 Teacher 参数，输入 Teacher 特征应输出高置信度
            tea_stu_outs = self.bbox_head(tea_x)
            check_scores(tea_stu_outs[0], "Cross Branch (Tea Feat -> Stu Head)")
            
            tea_outs = self.teacher.bbox_head(tea_x)
            check_scores(tea_outs[0], "Teacher Branch (Tea Feat -> Tea Head)")

        self.train() # 恢复训练模式
        print("[Diagnose] Done.\n")

    # def align_adapter_stats(self, data_loader, max_batches=50):
    #     """
    #     统计 Teacher 和 Student (Adapter Conv后) 的特征分布。
    #     直接修改 Adapter BN 的参数，使 Student 输出分布强制对齐 Teacher。
    #     """
    #     print(f"\n[Alignment] Starting BN Moment Matching ({max_batches} batches)...")
        
    #     # 准备累加器
    #     tea_stats = {l: {'sum': 0, 'sq_sum': 0, 'count': 0} for l in range(5)}
    #     stu_stats = {l: {'sum': 0, 'sq_sum': 0, 'count': 0} for l in range(5)}
        
    #     # 确保进入 Eval 模式，固定随机性
    #     self.eval()
    #     device = next(self.parameters()).device
        
    #     with torch.no_grad():
    #         for i, data in enumerate(data_loader):
    #             if i >= max_batches: break
                
    #             # 解包数据 (MMDet dataloader 通常返回 dict)
    #             # 注意：这取决于你的 dataloader 格式，通常 data['inputs'] 是 tensor list
    #             # Move data to device and normalize
    #             data = self.data_preprocessor(data, training=True)
    #             inputs = data['inputs']

    #             # 1. 获取 Teacher 特征 (Target)
    #             tea_feats = self.teacher.extract_feat(inputs)
                
    #             # 2. 获取 Student 原始特征 (Source) 并通过 Adapter 的 Conv 层
    #             raw_stu_feats = self.extract_feat(inputs)
                
    #             # 我们需要获取 Adapter 中 Conv 之后、BN 之前的数据
    #             # 因为我们要校准的是 BN 的输入(Student) 和 输出(Teacher)
    #             conv_stu_feats = []
    #             for lvl, feat in enumerate(raw_stu_feats):
    #                 # Adapter 结构: [0]=Conv, [1]=BN
    #                 conv_out = self.feat_adapter[lvl][0](feat) 
    #                 conv_stu_feats.append(conv_out)

    #             # 3. 累积统计量 (Online Mean/Std Algorithm)
    #             for lvl in range(5):
    #                 # Teacher Stats
    #                 t_f = tea_feats[lvl]
    #                 # 计算 Channel 维度的均值 (N, C, H, W) -> (C,)
    #                 # 我们希望 BN 使得 C 个通道对齐，所以要在 (N, H, W) 上求平均
    #                 tea_stats[lvl]['sum'] += t_f.sum(dim=(0, 2, 3))
    #                 tea_stats[lvl]['sq_sum'] += (t_f ** 2).sum(dim=(0, 2, 3))
    #                 tea_stats[lvl]['count'] += (t_f.shape[0] * t_f.shape[2] * t_f.shape[3])
                    
    #                 # Student Stats (Conv Output)
    #                 s_f = conv_stu_feats[lvl]
    #                 stu_stats[lvl]['sum'] += s_f.sum(dim=(0, 2, 3))
    #                 stu_stats[lvl]['sq_sum'] += (s_f ** 2).sum(dim=(0, 2, 3))
    #                 stu_stats[lvl]['count'] += (s_f.shape[0] * s_f.shape[2] * s_f.shape[3])
        
    #     print("[Alignment] Computing global stats and updating BN...")
        
    #     for lvl in range(5):
    #         # 计算 Teacher 的全局 Mean/Std
    #         count = tea_stats[lvl]['count']
    #         t_mean = tea_stats[lvl]['sum'] / count
    #         t_var = (tea_stats[lvl]['sq_sum'] / count) - (t_mean ** 2)
    #         t_std = torch.sqrt(torch.clamp(t_var, min=1e-6))
            
    #         # 计算 Student (Conv out) 的全局 Mean/Std
    #         count_s = stu_stats[lvl]['count']
    #         s_mean = stu_stats[lvl]['sum'] / count_s
    #         s_var = (stu_stats[lvl]['sq_sum'] / count_s) - (s_mean ** 2)
    #         s_std = torch.sqrt(torch.clamp(s_var, min=1e-6))
            
    #         # 获取 Adapter 的 BN 层
    #         bn_layer = self.feat_adapter[lvl][1]
    #         if isinstance(bn_layer, (nn.BatchNorm2d, nn.SyncBatchNorm)):
    #             bn_layer.weight.data.copy_(t_std)
    #             bn_layer.bias.data.copy_(t_mean)
                
    #             bn_layer.running_mean.data.copy_(s_mean)
    #             bn_layer.running_var.data.copy_(s_var)
                
    #             print(f"  Level P{lvl+3}: Aligned. \n    gamma set to ~{t_std.mean().item():.3f} (Tea Std)\n    beta set to ~{t_mean.mean().item():.3f} (Tea Mean)\n    running_mean set to ~{s_mean.mean().item():.3f}")

    #     print("[Alignment] Calibration Completed. Student is ready.\n")
    #     self.train() # 恢复训练


    def align_adapter_stats(self, data_loader, max_batches=50):
        """
        [Fixed for DDP] Align Adapter BN stats using global statistics across all ranks.
        """
        rank, world_size = get_dist_info()
        if rank == 0:
            print(f"\n[Alignment] Starting BN Moment Matching ({max_batches} batches) on {world_size} ranks...")
        
        # Initialize accumulators on device
        # Use tensors directly for easier all_reduce
        device = next(self.parameters()).device
        
        # 5 levels, each has sum, sq_sum, count
        # We store them in a list of tensors to reduce communication overhead
        # shape: [5 (levels), 3 (sum, sq_sum, count), C (channels)] 
        # Note: 'count' is scalar but we broadcast to C for shape consistency or keep separate
        
        # Simplified approach: accumulation dictionaries
        tea_stats = {l: {'sum': 0, 'sq_sum': 0, 'count': 0} for l in range(5)}
        stu_stats = {l: {'sum': 0, 'sq_sum': 0, 'count': 0} for l in range(5)}
        
        self.eval()
        
        with torch.no_grad():
            for i, data in enumerate(data_loader):
                if i >= max_batches: break
                
                data = self.data_preprocessor(data, training=True)
                inputs = data['inputs']

                # ... (Feature extraction logic remains the same) ...
                tea_feats = self.teacher.extract_feat(inputs)
                raw_stu_feats = self.extract_feat(inputs)
                conv_stu_feats = [self.feat_adapter[l][0](f) for l, f in enumerate(raw_stu_feats)]

                # Accumulate Local Stats
                for lvl in range(5):
                    t_f = tea_feats[lvl]
                    s_f = conv_stu_feats[lvl]
                    
                    # Sum over N, H, W (keep Channel dimension)
                    tea_stats[lvl]['sum'] += t_f.sum(dim=(0, 2, 3))
                    tea_stats[lvl]['sq_sum'] += (t_f ** 2).sum(dim=(0, 2, 3))
                    tea_stats[lvl]['count'] += (t_f.shape[0] * t_f.shape[2] * t_f.shape[3])
                    
                    stu_stats[lvl]['sum'] += s_f.sum(dim=(0, 2, 3))
                    stu_stats[lvl]['sq_sum'] += (s_f ** 2).sum(dim=(0, 2, 3))
                    stu_stats[lvl]['count'] += (s_f.shape[0] * s_f.shape[2] * s_f.shape[3])

        if rank == 0:
            print("[Alignment] Synchronizing stats across all ranks (AllReduce)...")

        # --- Synchronization Step (Crucial for DDP) ---
        for lvl in range(5):
            # 1. Stack data for this level
            # We need to communicate: tea_sum, tea_sq_sum, tea_count, stu_sum, stu_sq_sum, stu_count
            # Count needs to be a tensor to participate in all_reduce
            
            # Helper to convert scalar/tensor to device tensor
            def to_tensor(val):
                if isinstance(val, (int, float)):
                    return torch.tensor([val], device=device, dtype=torch.float32)
                return val.clone().detach() # ensure it's a tensor

            # Pack all stats into a single tensor list for clean reduction
            # Note: counts are scalars (total pixels), sums are vectors (channels)
            # It's easier to reduce them individually or padded.
            
            # Reduce Counts (Scalar)
            t_count_t = to_tensor(tea_stats[lvl]['count'])
            s_count_t = to_tensor(stu_stats[lvl]['count'])
            
            # Reduce Sums (Vector [C])
            t_sum_t = tea_stats[lvl]['sum']
            t_sq_sum_t = tea_stats[lvl]['sq_sum']
            s_sum_t = stu_stats[lvl]['sum']
            s_sq_sum_t = stu_stats[lvl]['sq_sum']

            # Perform AllReduce (Summation across all ranks)
            # Using mmengine's all_reduce helper which handles distributed backend automatically
            all_reduce(t_count_t, op='sum')
            all_reduce(s_count_t, op='sum')
            all_reduce(t_sum_t, op='sum')
            all_reduce(t_sq_sum_t, op='sum')
            all_reduce(s_sum_t, op='sum')
            all_reduce(s_sq_sum_t, op='sum')

            # --- Update BN Parameters using Global Stats ---
            
            # Global Teacher Stats
            # count is now total pixels across all GPUs
            global_t_count = t_count_t.item() 
            t_mean = t_sum_t / global_t_count
            t_var = (t_sq_sum_t / global_t_count) - (t_mean ** 2)
            t_std = torch.sqrt(torch.clamp(t_var, min=1e-6))

            # Global Student Stats
            global_s_count = s_count_t.item()
            s_mean = s_sum_t / global_s_count
            s_var = (s_sq_sum_t / global_s_count) - (s_mean ** 2)
            s_std = torch.sqrt(torch.clamp(s_var, min=1e-6))

            # Update Adapter BN
            bn_layer = self.feat_adapter[lvl][1]
            if isinstance(bn_layer, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                bn_layer.weight.data.copy_(t_std)
                bn_layer.bias.data.copy_(t_mean)
                bn_layer.running_mean.data.copy_(s_mean)
                bn_layer.running_var.data.copy_(s_var)
                
                if rank == 0:
                    print(f"  Level P{lvl+3}: Aligned (Global). \n    gamma: {t_std.mean():.3f}, beta: {t_mean.mean():.3f}")

        # Final Barrier to ensure everyone is done before training starts
        if dist.is_initialized():
            dist.barrier()
            
        if rank == 0:
            print("[Alignment] Calibration Completed. Student is ready.\n")
        self.train()
    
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
