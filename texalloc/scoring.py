import torch
import diff_gaussian_rasterization_v1 as raster
from fused_ssim import fused_ssim
from texalloc.rendering import settings

def scores(cameras,model,bg,opt,generator,log,step):
    # Separate RNG keeps scoring camera selection from perturbing training order.
    ids=torch.randperm(len(cameras),generator=generator)[:10].tolist()
    counts=None;weighted=None
    router=getattr(model,'_directional_moment_router',None) if step<15000 else None
    if router is not None:router.begin(step)
    for ci in ids:
        camera=cameras[ci]
        cfg=settings(camera,bg,opt.mult,metadata=False)._replace(sh_degree=model.active_sh_degree)
        args=dict(means3D=model.get_xyz,means2D=torch.zeros(len(model.get_xyz),4,device='cuda'),
            dc=model.get_features_dc,shs=model.get_features_rest,opacities=model.get_opacity_with_3D_filter,
            scales=model.get_scaling_with_3D_filter,rotations=model.get_rotation)
        image=raster.GaussianRasterizer(cfg)(**args)[0]
        gt=camera.original_image.cuda();error=(image-gt).abs().mean(0)
        # Formula follows upstream, with an explicit flat-error guard.
        span=error.max()-error.min();normalized=torch.where(span>0,(error-error.min())/span.clamp_min(1e-12),torch.zeros_like(error))
        mask=(normalized>.1).int()
        photometric=.8*(image-gt).abs().mean()+.2*(1-fused_ssim(image[None],gt[None]))
        metric=raster.GaussianRasterizer(cfg._replace(get_flag=True,metric_map=mask))(**args)[2]
        counts=metric.clone() if counts is None else counts+metric
        weighted=photometric*metric if weighted is None else weighted+photometric*metric
        if router is not None:router.observe(ci,camera,bg,opt,image)
    span=weighted.max()-weighted.min()
    prune=torch.where(span>0,(weighted-weighted.min())/span.clamp_min(1e-12),torch.zeros_like(weighted))
    import json
    with log.open('a') as f:f.write(json.dumps(dict(step=step,cameras=[cameras[i].image_name for i in ids],views=10,error_threshold=.1))+'\n')
    if router is not None:router.finish()
    return torch.div(counts,10,rounding_mode='floor'),prune
