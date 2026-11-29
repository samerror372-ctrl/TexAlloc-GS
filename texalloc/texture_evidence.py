import gzip
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import diff_gaussian_rasterization_v1 as raster
from texalloc.projection import compute_projected_axes_subset
from utils.general_utils import build_rotation
from texalloc.rendering import render
from texalloc.texture import describe

def eigenvalues(x):
    middle = (x[..., 0] + x[..., 2]) * .5
    radius = torch.sqrt(((x[..., 0] - x[..., 2]) * .5).square() + x[..., 1].square())
    return middle + radius, middle - radius


def deficit_tensor(gt, predicted, amplitude, policy):
    """Closed-form positive spectral part; packed xx,xy,yy. Shapes [...,3]."""
    eps = policy['epsilon']
    denominator = gt[..., 0] + gt[..., 2] + predicted[..., 0] + predicted[..., 2] + eps
    residual = (gt - predicted) / denominator[..., None]
    hi, lo = eigenvalues(residual)
    upper = (hi - policy['tau']).clamp_min(0)
    lower = (lo - policy['tau']).clamp_min(0)
    gap = hi - lo
    factor = (upper - lower) / gap.clamp_min(1e-8)
    intercept = lower - factor * lo
    result = residual * factor[..., None]
    result = result + torch.stack((intercept, torch.zeros_like(intercept), intercept), -1)
    isotropic = ((hi + lo) * .5 - policy['tau']).clamp_min(0)
    isotropic = torch.stack((isotropic, torch.zeros_like(isotropic), isotropic), -1)
    result = torch.where((gap > 1e-8)[..., None], result, isotropic)

    gh, gl = eigenvalues(gt)
    rh, rl = eigenvalues(predicted)
    gt_anisotropy = (gh - gl) / (gh + gl).clamp_min(eps)
    render_anisotropy = (rh - rl) / (rh + rl).clamp_min(eps)
    cosine_twice = ((gt[..., 0] - gt[..., 2]) * (predicted[..., 0] - predicted[..., 2]) +
                    4 * gt[..., 1] * predicted[..., 1]) / ((gh - gl) * (rh - rl)).clamp_min(eps)
    sin_squared = .5 * (1 - cosine_twice.clamp(-1, 1))
    spectrum_difference = ((gh - rh).abs() + (gl - rl).abs()) / denominator
    misaligned = ((gt_anisotropy >= policy['misalignment_anisotropy']) &
                  (render_anisotropy >= policy['misalignment_anisotropy']) &
                  (spectrum_difference <= policy['misalignment_spectrum_tolerance']) &
                  (sin_squared >= policy['misalignment_sin2']))
    reliability = ((amplitude - policy['noise_floor']) /
                   (policy['reliable_amplitude'] - policy['noise_floor'])).clamp(0, 1)
    valid = (reliability >= policy['minimum_reliability']) & ~misaligned
    result = result * torch.where(valid, reliability, 0)[..., None]
    return result, valid, misaligned


def choose_axes(scores, mass, strength, coherence, longest, policy):
    values, axes = scores.topk(2, dim=1)
    margin = (values[:, 0] - values[:, 1]) / values[:, 0].clamp_min(1e-12)
    under = strength / mass.clamp_min(1e-12)
    confidence = coherence / mass.clamp_min(1e-12)
    routed = ((mass > 0) & (under >= policy['under_strength_floor']) &
              (confidence >= policy['directional_anisotropy']) &
              (values[:, 0] > 0) & (margin >= policy['axis_margin']))
    return torch.where(routed, axes[:, 0], longest), routed, under, margin


def binary_parameters_on_axis(xyz, scales, quaternion, axes, fraction=.5):
    if not 0 < fraction < 1:
        raise ValueError('Invalid moment fraction')
    rotation = build_rotation(quaternion)
    direction = rotation.gather(2, axes[:, None, None].expand(-1, 3, 1)).squeeze(2)
    offset = direction * scales.gather(1, axes[:, None]) * (1 - fraction ** 2) ** .5
    child_scales = scales.clone()
    child_scales.scatter_(1, axes[:, None], scales.gather(1, axes[:, None]) * fraction)
    return torch.cat((xyz - offset, xyz + offset)), child_scales.repeat(2, 1)


def tensor_hash(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class TextureEvidence:
    def __init__(self, model, cameras, cache, policy, output, population):
        self.model = model
        self.cameras = cameras
        self.cache = cache
        self.policy = policy
        self.output = Path(output)
        self.population = population
        self.axes = None
        self.total = dict(events=0, selected_parents=0, direction_routed=0,
                          changed_from_longest=0, fallback=0, diagnostic_views=0,
                          metadata_rgb_equal_checks=0, pure_orientation_samples=0)

    @torch.no_grad()
    def begin(self, step):
        m = self.model
        self.step = step
        self.n = len(m.get_xyz)
        absolute = torch.nan_to_num(m.xyz_gradient_accum_abs / m.denom, nan=0.)
        opt = self.opt
        # Same pre-VCD native split qualifiers. No diagnostic can add a row.
        eligible = ((absolute.norm(dim=-1) >= opt.grad_abs_thresh) &
                    (m.get_scaling.max(1).values > opt.dense * self.extent))
        self.rows = eligible.nonzero().flatten()
        self.scores = m.get_xyz.new_zeros(len(self.rows), 3)
        self.mass = m.get_xyz.new_zeros(len(self.rows))
        self.strength = torch.zeros_like(self.mass)
        self.coherence = torch.zeros_like(self.mass)
        self.views = []
        self.misaligned_samples = 0
        if hasattr(self, "allocator"): self.allocator.begin()

    @torch.no_grad()
    def observe(self, camera_index, camera, background, opt, reference_image):
        if not len(self.rows):
            return
        m = self.model
        p = self.policy
        result = render(camera, m, background, opt.mult, training=False, collect=True)
        if not torch.equal(result['image'], reference_image):
            raise AssertionError('Diagnostic metadata/tape changed FastGS scoring RGB')
        self.total['metadata_rgb_equal_checks'] += 1
        metadata = result['metadata'][self.rows]
        active = ((result['radii'][self.rows] > 0) &
                  (metadata[:, 6] > p['transmittance_threshold']) &
                  (m.get_opacity[self.rows, 0] > p['opacity_threshold']))
        if not bool(active.any()):
            return
        positions = active.nonzero().flatten()
        rows = self.rows[positions]
        data = metadata[positions]
        gt, gt_amplitude = self.cache.get(camera_index)
        predicted, render_amplitude = describe(reference_image[None], levels=4)
        xx, xy, yy = data[:, 0], data[:, 1], data[:, 2]
        l11 = xx.clamp_min(1e-8).sqrt()
        l21 = xy / l11
        l22 = (yy - l21.square()).clamp_min(1e-8).sqrt()
        first = torch.stack((l11, l21), 1) * .5
        second = torch.stack((torch.zeros_like(l22), l22), 1) * .5
        offsets = torch.stack((torch.zeros_like(first), first, -first, second, -second), 1)
        points = data[:, None, 3:5] + offsets
        h, w = reference_image.shape[-2:]
        inside = ((points[..., 0] >= 0) & (points[..., 0] <= w - 1) &
                  (points[..., 1] >= 0) & (points[..., 1] <= h - 1))
        grid = points / points.new_tensor([w - 1, h - 1]) * 2 - 1
        grid = grid.reshape(1, 1, -1, 2)
        def sample(image):
            if image.ndim == 2:
                image = image[None, None]
            elif image.ndim == 3:
                image = image[:, None]
            return F.grid_sample(image, grid, align_corners=True).reshape(image.shape[1], len(rows), 5).permute(1, 2, 0)
        g = sample(gt)
        r = sample(predicted)
        amplitude = torch.maximum(sample(gt_amplitude), sample(render_amplitude))[..., 0]
        deficit, valid, misaligned = deficit_tensor(g, r, amplitude, p)
        valid = valid & inside
        deficit = deficit * inside[..., None]
        count = valid.sum(1)
        averaged = deficit.sum(1) / count.clamp_min(1)[:, None]
        axes = compute_projected_axes_subset(data[:, 3:5], data[:, 5],
                                            m.get_scaling[rows], m.get_rotation[rows], camera)
        x, y = axes[..., 0], axes[..., 1]
        q = (averaged[:, 0, None] * x.square() + 2 * averaged[:, 1, None] * x * y +
             averaged[:, 2, None] * y.square()).clamp_min(0)
        zero = reference_image.new_zeros(h, w)
        stats = raster.replay_joint(result['tape'], zero, zero)
        weight = stats[rows, 0] / (h * w)
        weight = torch.where(count > 0, weight, 0)
        hi, lo = eigenvalues(averaged)
        trace = hi + lo
        coherence = (hi - lo) / trace.clamp_min(p['epsilon'])
        if hasattr(self, "allocator"):
            self.allocator.observe(camera, positions, grid, valid, deficit, weight, axes)
        self.scores[positions] += weight[:, None] * q
        self.mass[positions] += weight
        self.strength[positions] += weight * trace
        self.coherence[positions] += weight * coherence
        self.misaligned_samples += int((misaligned & inside).sum())
        self.views.append(camera.image_name)
        self.total['diagnostic_views'] += 1

    @torch.no_grad()
    def finish(self):
        self.axes = self.model.get_scaling.argmax(1)
        self.routed = torch.zeros(self.n, dtype=torch.bool, device=self.axes.device)
        longest = self.axes[self.rows]
        chosen, routed, self.under, self.margin = choose_axes(
            self.scores, self.mass, self.strength, self.coherence, longest, self.policy)
        self.axes[self.rows] = chosen
        self.routed[self.rows] = routed
        self.total['pure_orientation_samples'] += self.misaligned_samples

    @torch.no_grad()
    def record_selected(self, selected):
        selected = selected[:self.n]
        rows = selected.nonzero().flatten()
        longest = self.model.get_scaling[:self.n].argmax(1)[rows]
        chosen = self.axes[rows]
        routed = self.routed[rows]
        stats = dict(step=self.step, selected_parents=len(rows),
                     direction_routed=int(routed.sum()), changed_from_longest=int((chosen != longest).sum()),
                     fallback=int((~routed).sum()), pre_vcd_split_candidates=len(self.rows),
                     diagnostic_views=self.views, pure_orientation_samples=self.misaligned_samples,
                     selected_axis_counts=torch.bincount(chosen, minlength=3).tolist(),
                     longest_axis_counts=torch.bincount(longest, minlength=3).tolist(),
                     selected_uid_sha256=tensor_hash(self.population.uid[rows]),
                     same_parent_two_children=True, candidate_policy='unchanged native FastGS VCD + abs + size',
                     geometry='moment r=.5; existing3D principal axis only')
        if hasattr(self, 'entropy'):
            stats['extra_roots'] = self.allocator.last_extra
            stats['same_parent_two_children'] = self.allocator.last_extra == 0
            stats['final_children'] = 2*len(rows)+2*self.allocator.last_extra
        folder = self.output / 'direction_decisions'
        folder.mkdir(exist_ok=True)
        with gzip.open(folder / f'{self.step:05d}.pt.gz', 'wb', compresslevel=1) as f:
            torch.save(dict(uid=self.population.uid[rows].cpu(), axis=chosen.cpu(),
                            longest=longest.cpu(), routed=routed.cpu(),
                            pre_vcd_rows=self.rows.cpu(), scores=self.scores.cpu(), mass=self.mass.cpu(),
                            under=self.under.cpu(), margin=self.margin.cpu()), f)
        with (self.output / 'direction_events.jsonl').open('a') as f:
            f.write(json.dumps(stats) + '\n')
        self.total['events'] += 1
        for key in ['selected_parents', 'direction_routed', 'changed_from_longest', 'fallback']:
            self.total[key] += stats[key]
        (self.output / 'direction_summary.json').write_text(json.dumps(self.total, indent=2) + '\n')

