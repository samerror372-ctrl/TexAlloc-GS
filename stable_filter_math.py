"""Stable evaluation of the existing SAD-GS 3D-filter formulas.

The filter is a nonlearned buffer. These formulas do not clamp, repair, prune,
or replace model values, and do not change opacity-reset optimizer semantics.
"""
import math
import torch


def filtered_scaling(log_scales, filters):
    log_filter = filters.abs().log()
    return (.5 * torch.logaddexp(2. * log_scales, 2. * log_filter)).exp()


def filtered_opacity(log_scales, logits, filters, opacity_activation=torch.sigmoid):
    log_ratio = 2. * (filters.abs().log() - log_scales)
    # log(1 + (filter/scale)^2), without a determinant product, a division,
    # or the threshold approximation of the default softplus implementation.
    log_coef = -.5 * torch.logaddexp(torch.zeros_like(log_ratio), log_ratio).sum(dim=1)
    return opacity_activation(logits) * log_coef.exp()[:, None]


def reset_opacity(model, decay_factor=.1):
    if not math.isfinite(decay_factor) or not 0. < decay_factor <= 1.:
        raise ValueError('opacity decay_factor must be finite and in (0, 1]')
    if model.opacity_activation is torch.sigmoid:
        if decay_factor == 1.:
            replacement = model._opacity.detach().clone()
        else:
            log_complement = model._opacity.new_tensor(math.log1p(-decay_factor))
            replacement = math.log(decay_factor) - torch.logaddexp(-model._opacity, log_complement)
    else:
        replacement = model.inverse_opacity_activation(model.opacity_activation(model._opacity) * decay_factor)
    tensors = model.replace_tensor_to_optimizer(replacement, 'opacity')
    model._opacity = tensors['opacity']

