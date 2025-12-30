import os
import numpy as np
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper

from mmdet.registry import HOOKS

@HOOKS.register_module()
class GradSaverHook(Hook):

    def __init__(self, loss_keys,tag='neck', log_interval=50, out_dir=None):
        self.tag = tag
        self.log_interval = log_interval
        self.out_dir = out_dir  
        self.loss_keys = loss_keys

    def before_run(self, runner):
        base = self.out_dir or os.path.join(runner.work_dir, 'gradients')
        os.makedirs(base, exist_ok=True)
        self.out_dir = base

    def after_train_iter(self, runner,
                         batch_idx,
                         data_batch,
                         outputs,):
        if runner.iter % self.log_interval != 0:
            return

        model = runner.model
        if is_model_wrapper(model):
            model = model.module
            
        optim = runner.optim_wrapper.optimizer
        
        optim.zero_grad()
        # losses = outputs['loss']
        

        grad_dict = {}
        for key in self.loss_keys:
            loss = outputs.get(key, None)
            if loss is None:
                continue
            loss.backward(retain_graph=True)

            for name, p in model.named_parameters():
                if self.tag in name and p.grad is not None:
                    grad_dict[name.replace('.', '/')] = p.grad.detach().cpu().numpy()
            
            optim.zero_grad()
        path = os.path.join(self.out_dir, f'iter_{runner.iter:06d}.npz')
        np.savez_compressed(path, **grad_dict)