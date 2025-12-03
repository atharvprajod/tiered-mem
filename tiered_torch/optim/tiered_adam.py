"""
TieredAdam optimizer - Adam optimizer with tiered memory support
"""

import torch
import math
from typing import Any, Dict, Optional, Union

class TieredAdam(torch.optim.Optimizer):
    """
    Implements Adam algorithm with tiered memory support.
    
    This optimizer extends the standard Adam optimizer to work with tiered memory.
    The optimizer state (momentum and variance estimates) is allocated in tiered memory,
    allowing training of very large models that exceed system DRAM capacity.
    
    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        amsgrad (boolean, optional): whether to use the AMSGrad variant of this
            algorithm from the paper `On the Convergence of Adam and Beyond`_
            (default: False)
    """
    
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0, amsgrad=False):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        
        defaults = dict(lr=lr, betas=betas, eps=eps,
                       weight_decay=weight_decay, amsgrad=amsgrad)
        super(TieredAdam, self).__init__(params, defaults)
    
    def __setstate__(self, state):
        super(TieredAdam, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('amsgrad', False)
    
    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.
        
        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            max_exp_avg_sqs = []
            state_steps = []
            beta1, beta2 = group['betas']
            
            for p in group['params']:
                if p.grad is not None:
                    params_with_grad.append(p)
                    if p.grad.is_sparse:
                        raise RuntimeError('TieredAdam does not support sparse gradients')
                    grads.append(p.grad)
                    
                    state = self.state[p]
                    # Lazy state initialization
                    if len(state) == 0:
                        # Initialize optimizer state in tiered memory
                        try:
                            import tiered_torch as tt
                            state['step'] = torch.tensor(0.)
                            state['exp_avg'] = tt.empty_like(p, memory_format=torch.preserve_format)
                            state['exp_avg_sq'] = tt.empty_like(p, memory_format=torch.preserve_format)
                            
                            if group['amsgrad']:
                                state['max_exp_avg_sq'] = tt.empty_like(p, memory_format=torch.preserve_format)
                        except ImportError:
                            # Fallback to regular tensors if tiered_torch not available
                            state['step'] = torch.tensor(0.)
                            state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                            state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                            
                            if group['amsgrad']:
                                state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    
                    exp_avgs.append(state['exp_avg'])
                    exp_avg_sqs.append(state['exp_avg_sq'])
                    
                    if group['amsgrad']:
                        max_exp_avg_sqs.append(state['max_exp_avg_sq'])
                    
                    state_steps.append(state['step'])
            
            self._update_params(params_with_grad, grads, exp_avgs, exp_avg_sqs, 
                              max_exp_avg_sqs, state_steps, group, beta1, beta2)
        
        return loss
    
    def _update_params(self, params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs,
                      state_steps, group, beta1, beta2):
        """Update parameters using Adam algorithm."""
        for i, param in enumerate(params):
            grad = grads[i]
            exp_avg = exp_avgs[i]
            exp_avg_sq = exp_avg_sqs[i]
            step_t = state_steps[i]
            
            if len(max_exp_avg_sqs) > 0:
                max_exp_avg_sq = max_exp_avg_sqs[i]
            
            step_t += 1
            
            # Decay the first and second moment running average coefficient
            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            
            if group['amsgrad']:
                # Maintains the maximum of all 2nd moment running avg. till now
                torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                # Use the max. for normalizing running avg. of gradient
                denom = max_exp_avg_sq.sqrt().add_(group['eps'])
            else:
                denom = exp_avg_sq.sqrt().add_(group['eps'])
            
            step = step_t.item()
            bias_correction1 = 1 - beta1 ** step
            bias_correction2 = 1 - beta2 ** step
            
            step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1
            
            param.addcdiv_(exp_avg, denom, value=-step_size)
            
            # Apply weight decay
            if group['weight_decay'] != 0:
                param.add_(param, alpha=-group['weight_decay'] * group['lr'])
    
    def state_dict(self) -> Dict[str, Any]:
        """Return the state of the optimizer as a dict.
        
        Returns:
            dict: optimizer state
        """
        return {
            'state': self.state,
            'param_groups': self.param_groups,
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load the optimizer state.
        
        Args:
            state_dict (dict): optimizer state. Should be an object returned
                from a call to :meth:`state_dict`.
        """
        state_dict = state_dict.copy()
        state = state_dict.pop('state')
        param_groups = state_dict.pop('param_groups')
        
        # Validate the state dict
        if len(state_dict) > 0:
            raise ValueError(f"Unknown keys in state dict: {list(state_dict.keys())}")
        
        # Load the state and param groups
        self.state = state
        self.param_groups = param_groups
    
    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        """Add a param group to the optimizer's param_groups.
        
        This can be useful when fine tuning a pre-trained network as frozen layers can be made
        trainable and added to the optimizer as training progresses.
        
        Args:
            param_group (dict): Specifies what Tensors should be optimized along with group
                specific optimization options.
        """
        
        def _check_type(name, obj, expected_type):
            if not isinstance(obj, expected_type):
                raise TypeError(f"expected {name} to be of type {expected_type.__name__}, "
                              f"but got {type(obj).__name__}")
        
        _check_type("param_group", param_group, dict)
        
        if 'params' not in param_group:
            raise KeyError("param_group must contain key 'params'")
        
        # Check that all parameters are actually parameters
        for param in param_group['params']:
            _check_type("param in param_group['params']", param, torch.nn.Parameter)
        
        # Check that all parameters have requires_grad=True
        for param in param_group['params']:
            if not param.requires_grad:
                raise ValueError("All parameters in a parameter group must have requires_grad=True")
        
        # Check that parameters are not duplicated
        param_set = set()
        for group in self.param_groups:
            param_set.update(set(group['params']))
        
        if any(param in param_set for param in param_group['params']):
            raise ValueError("Some parameters appear in more than one parameter group")
        
        # Set defaults for the new param group
        for name, default in self.defaults.items():
            param_group.setdefault(name, default)
        
        params = param_group['params']
        if isinstance(params, torch.nn.Parameter):
            param_group['params'] = [params]
        elif isinstance(params, set):
            raise TypeError('optimizer parameters need to be organized in ordered collections, but '
                           'the ordering of tensors in sets will change between runs. Please use a list instead.')
        else:
            param_group['params'] = list(params)
        
        self.param_groups.append(param_group)
    
    def zero_grad(self, set_to_none: bool = False) -> None:
        """Set the gradients of all optimized torch.Tensor's to zero.
        
        Args:
            set_to_none (bool): instead of setting to zero, set the grads to None.
                This is useful if you want to reduce memory usage during gradient accumulation.
                When set to None, accessing the gradient will raise an error.
        """
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        if p.grad.grad_fn is not None:
                            p.grad.detach_()
                        else:
                            p.grad.requires_grad_(False)
                        p.grad.zero_()
    
    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + ' ('
        for i, group in enumerate(self.param_groups):
            format_string += '\n'
            format_string += f'Parameter Group {i}\n'
            for key in sorted(group.keys()):
                if key != 'params':
                    format_string += f'    {key}: {group[key]}\n'
        format_string += ')'
        return format_string