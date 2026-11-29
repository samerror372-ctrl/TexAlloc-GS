#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from utils.general_utils import build_rotation

def compute_projected_axes_subset(means2D, depths, scales, rotations, viewpoint_camera):
    """
    Computes projected 2D axes for a SUBSET of Gaussians using pre-computed means2D/depths.
    """
    with torch.no_grad():
        fx = viewpoint_camera.focal_x
        fy = viewpoint_camera.focal_y
        
        # 1. Back-project means2D to Camera Space (x, y)
        # u = (x/z)*fx + cx  =>  x = (u - cx) * z / fx
        # We need this to build the Jacobian at the correct location
        W = viewpoint_camera.image_width
        H = viewpoint_camera.image_height
        
        # Normalize means2D to pixels relative to center (assuming cx=W/2, cy=H/2 for simplicity 
        # or use actual projection matrix if needed, but standard pinhole approx is usually fine here)
        # Note: means2D from rasterizer is in Pixel Coordinates [0, W], [0, H]
        
        vec_x = (means2D[:, 0] - W * 0.5) * (depths / fx)
        vec_y = (means2D[:, 1] - H * 0.5) * (depths / fy)
        
        # 2. Build Jacobian J per point
        # J = [ fx/z   0     -fx*x/z^2 ]
        #     [ 0      fy/z  -fy*y/z^2 ]
        
        inv_z = 1.0 / (depths + 1e-7)
        inv_z2 = inv_z * inv_z
        
        J_00 = fx * inv_z
        J_02 = -fx * vec_x * inv_z2
        J_11 = fy * inv_z
        J_12 = -fy * vec_y * inv_z2
        
        # 3. Rotate and Scale Axes in Camera Space
        # Get World->View rotation
        W_view = viewpoint_camera.world_view_transform.transpose(0, 1) # [4, 4]
        R_view = W_view[:3, :3] # [3, 3]
        
        # Convert quaternions to rotation matrices [N, 3, 3]
        R_local = build_rotation(rotations) 
        
        # R_total = R_view @ R_local
        # Expand R_view to match batch size
        R_view_batch = R_view.unsqueeze(0).expand(scales.shape[0], -1, -1)
        R_total = torch.bmm(R_view_batch, R_local) # [N, 3, 3]
        
        # Scale axes: Axis_vectors = R_total * Scales
        # scales is [N, 3]. We broadcast multiply columns.
        # This gives us the 3 axes (columns) in Camera coordinates
        axes_cam = R_total * scales.unsqueeze(1) # [N, 3, 3]
        
        # 4. Project Axes to 2D
        ax_x = axes_cam[:, 0, :] # [N, 3] (x-component of axis 0, 1, 2)
        ax_y = axes_cam[:, 1, :]
        ax_z = axes_cam[:, 2, :]
        
        # u = J00*x + J02*z
        # v = J11*y + J12*z
        u_vec = J_00.unsqueeze(1) * ax_x + J_02.unsqueeze(1) * ax_z
        v_vec = J_11.unsqueeze(1) * ax_y + J_12.unsqueeze(1) * ax_z
        
        # [N, 3, 2]
        return torch.stack([u_vec, v_vec], dim=2)
