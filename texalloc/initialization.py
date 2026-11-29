import time
import torch
from utils.sh_utils import RGB2SH

def append_bbox(gaussians):
    start = time.time()
    with torch.no_grad():
        print('Sampling 6 faces of bounding box...')
        xyz = gaussians.get_xyz
        min_bound = xyz.min(dim=0)[0]
        max_bound = xyz.max(dim=0)[0]
        N = 16
        new_xyz_list = []
        y_range = torch.linspace(min_bound[1], max_bound[1], N, device='cuda')
        z_range = torch.linspace(min_bound[2], max_bound[2], N, device='cuda')
        Y, Z = torch.meshgrid(y_range, z_range, indexing='ij')
        Y = Y.reshape(-1)
        Z = Z.reshape(-1)
        X_min = torch.full_like(Y, min_bound[0])
        new_xyz_list.append(torch.stack([X_min, Y, Z], dim=-1))
        X_max = torch.full_like(Y, max_bound[0])
        new_xyz_list.append(torch.stack([X_max, Y, Z], dim=-1))
        x_range = torch.linspace(min_bound[0], max_bound[0], N, device='cuda')
        X, Z = torch.meshgrid(x_range, z_range, indexing='ij')
        X = X.reshape(-1)
        Z = Z.reshape(-1)
        Y_min = torch.full_like(X, min_bound[1])
        new_xyz_list.append(torch.stack([X, Y_min, Z], dim=-1))
        Y_max = torch.full_like(X, max_bound[1])
        new_xyz_list.append(torch.stack([X, Y_max, Z], dim=-1))
        X, Y = torch.meshgrid(x_range, y_range, indexing='ij')
        X = X.reshape(-1)
        Y = Y.reshape(-1)
        Z_min = torch.full_like(X, min_bound[2])
        new_xyz_list.append(torch.stack([X, Y, Z_min], dim=-1))
        Z_max = torch.full_like(X, max_bound[2])
        new_xyz_list.append(torch.stack([X, Y, Z_max], dim=-1))
        all_new_xyz = torch.cat(new_xyz_list, dim=0)
        num_new = all_new_xyz.shape[0]
        grey = torch.tensor([0.5, 0.5, 0.5], device='cuda').unsqueeze(0).repeat(num_new, 1)
        features_dc = RGB2SH(grey).unsqueeze(1)
        features_rest = torch.zeros((num_new, (gaussians.max_sh_degree + 1) ** 2 - 1, 3), device='cuda')
        opacities = gaussians.inverse_opacity_activation(0.05 * torch.ones((num_new, 1), device='cuda'))
        step = (max_bound - min_bound).mean() / N
        dist2 = step ** 2
        scales = torch.log(torch.sqrt(dist2)).unsqueeze(0).repeat(num_new, 3)
        rots = torch.zeros((num_new, 4), device='cuda')
        rots[:, 0] = 1
        new_tmp_radii = torch.zeros(num_new, device='cuda')
        new_filter_3D = torch.zeros((num_new, 1), device='cuda')
        gaussians.densification_postfix(all_new_xyz, features_dc, features_rest, opacities, scales, rots, new_tmp_radii, new_filter_3D)
        print(f'Added {num_new} points on bounding box faces.')
        print(f'Sampling 6 faces of bounding box took {time.time() - start:.4f} seconds')
