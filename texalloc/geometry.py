import torch
from utils.general_utils import build_rotation
from texalloc.texture_evidence import binary_parameters_on_axis

def consume_original_split_rng(scales,N=2):
    stds=scales.repeat(N,1)
    # Identical native draw shape, dtype, device, mean and standard deviation.
    # The result is discarded solely for the explicit RNG-consumption control.
    torch.normal(mean=torch.zeros((stds.size(0),3),device=stds.device),std=stds)

@torch.no_grad()
def mixed_children(xyz, scales, quaternion, axes, extra, fraction=.5):
    """Return final children and explicit indices into the ORIGINAL root list."""
    count = len(xyz)
    centers, widths = binary_parameters_on_axis(xyz, scales, quaternion, axes, fraction)
    sources = torch.arange(count, device=xyz.device).repeat(2)
    if not bool(extra.any()):
        return centers, widths, sources
    ordinary = ~extra.repeat(2)
    selected = extra.nonzero().flatten()
    first_xyz, first_scales = binary_parameters_on_axis(
        xyz[selected], scales[selected], quaternion[selected], axes[selected], fraction)
    extra_xyz, extra_scales = binary_parameters_on_axis(
        first_xyz, first_scales, quaternion[selected].repeat(2, 1), axes[selected].repeat(2), fraction)
    return (torch.cat((centers[ordinary], extra_xyz)),
            torch.cat((widths[ordinary], extra_scales)),
            torch.cat((sources[ordinary], selected.repeat(4))))

def ranked_selection(scores, eligible, quota, generator):
    """Top scores with independent random ordering for exact ties only."""
    pool = eligible.nonzero().flatten()
    selected = torch.zeros_like(eligible)
    if not len(pool) or not quota:
        return selected
    pool = pool[torch.randperm(len(pool), device=pool.device, generator=generator)]
    order = torch.argsort(scores[pool], descending=True, stable=True)
    selected[pool[order[:min(quota, len(pool))]]] = True
    return selected
