"""
TieredSGD optimizer - SGD optimizer with tiered memory support
"""

import torch
from typing import Any, Dict, Optional, Union

class TieredSGD(torch.optim.Optimizer):
    """
    Implements SGD algorithm with tiered memory support.
    
    This optimizer extends the standard SGD optimizer to work with tiered memory.
    The optimizer state (momentum buffer) is allocated in tiered memory,
    allowing training of very large models that exceed system DRAM capacity.
    
    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float): learning rate (default: 1e-3)
        momentum (float, optional): momentum factor (default: 0)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        dampening (float, optional): dampening for momentum (default: 0)
        nesterov (bool, optional): enables Nesterov momentum (default: False)
    """
    
    def __init__(self, params, lr=1e-3, momentum=0, dampening=0,
                 weight_decay=0, nesterov=False):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        
        defaults = dict(lr=lr, momentum=momentum, dampening=dampening,
                       weight_decay=weight_decay, nesterov=nesterov)
        super(TieredSGD, self).__init__(params, defaults)
    
    def __setstate__(self, state):
        super(TieredSGD, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('nesterov', False)
    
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
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                d_p = p.grad
                if weight_decay != 0:
                    d_p = d_p.add(p, alpha=weight_decay)
                
                if momentum != 0:
                    param_state = self.state[p]
                    
                    # Lazy state initialization
                    if 'momentum_buffer' not in param_state:
                        try:
                            import tiered_torch as tt
                            buf = param_state['momentum_buffer'] = tt.empty_like(p)
                            buf.zero_()
                        except ImportError:
                            # Fallback to regular tensor if tiered_torch not available
                            buf = param_state['momentum_buffer'] = torch.zeros_like(p)
                    
                    buf = param_state['momentum_buffer']
                    buf.mul_(momentum).add_(d_p, alpha=1 - dampening)
                    
                    if nesterov:
                        d_p = d_p.add(buf, alpha=momentum)
                    else:
                        d_p = buf
                
                p.add_(d_p, alpha=-group['lr'])
        
        return loss
    
    # The rest of the methods are identical to TieredAdam
    # (state_dict, load_state_dict, add_param_group, zero_grad, __repr__)
    # For brevity, we'll inherit these from the base class
    
    def state_dict(self) -> Dict[str, Any]:
        """Return the state of the optimizer as a dict."""
        return {
            'state': self.state,
            'param_groups': self.param_groups,
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load the optimizer state."""
        state_dict = state_dict.copy()
        state = state_dict.pop('state')
        param_groups = state_dict.pop('param_groups')
        
        if len(state_dict) > 0:
            raise ValueError(f"Unknown keys in state dict: {list(state_dict.keys())}")
        
        self.state = state
        self.param_groups = param_groups
    
    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        """Add a param group to the optimizer's param_groups."""
        
        def _check_type(name, obj, expected_type):
            if not isinstance(obj, expected_type):
                raise TypeError(f"expected {name} to be of type {expected_type.__name__}, "
                              f"but got {type(obj).__name__}")
        
        _check_type("param_group", param_group, dict)
        
        if 'params' not in param_group:
            raise KeyError("param_group must contain key 'params'")
        
        for param in param_group['params']:
            _check_type("param in param_group['params']", param, torch.nn.Parameter)
        
        for param in param_group['params']:
            if not param.requires_grad:
                raise ValueError("All parameters in a parameter group must have requires_grad=True")
        
        param_set = set()
        for group in self.param_groups:
            param_set.update(set(group['params']))
        
        if any(param in param_set for param in param_group['params']):
            raise ValueError("Some parameters appear in more than one parameter group")
        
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
        """Set the gradients of all optimized torch.Tensor's to zero."""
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