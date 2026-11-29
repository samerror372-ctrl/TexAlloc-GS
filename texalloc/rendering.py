import math
import torch
import diff_gaussian_rasterization_v1 as raster

def settings(camera,background,mult,*,metadata=True,tape=None):
    return raster.GaussianRasterizationSettings(image_height=camera.image_height,image_width=camera.image_width,
        tanfovx=math.tan(camera.FoVx/2),tanfovy=math.tan(camera.FoVy/2),bg=background,scale_modifier=1.,
        viewmatrix=camera.world_view_transform,projmatrix=camera.full_proj_transform,sh_degree=0,
        campos=camera.camera_center,mult=mult,prefiltered=False,debug=False,get_flag=False,
        metric_map=torch.empty(0,device=background.device,dtype=torch.int32),collect_sad_stats=metadata,replay_tape=tape)

def render(camera,model,background,mult,*,training=True,collect=False):
    if torch.cuda.current_stream()!=torch.cuda.default_stream():raise RuntimeError('Upstream CompactBox currently requires default stream')
    tape={} if collect else None
    cfg=settings(camera,background,mult,metadata=collect,tape=tape)._replace(sh_degree=model.active_sh_degree)
    screen=torch.zeros(len(model.get_xyz),4,device=model.get_xyz.device,requires_grad=training)
    if training:screen.retain_grad()
    output=raster.GaussianRasterizer(cfg)(means3D=model.get_xyz,means2D=screen,dc=model.get_features_dc,
        shs=model.get_features_rest,opacities=model.get_opacity_with_3D_filter,
        scales=model.get_scaling_with_3D_filter,rotations=model.get_rotation)
    return dict(image=output[0],radii=output[1],metadata=output[3],viewspace=screen,tape=tape)

def optimizer_step(model,visible):
    if not len(visible):
        model.optimizer.zero_grad(set_to_none=True);model.shoptimizer.zero_grad(set_to_none=True)
        return
    model.optimizer.step();model.optimizer.zero_grad(set_to_none=True)
    model.shoptimizer.step(visible,len(visible));model.shoptimizer.zero_grad(set_to_none=True)
