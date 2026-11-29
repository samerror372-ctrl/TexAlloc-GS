from pathlib import Path
import hashlib
from PIL import Image
import torch
from texalloc.rendering import render
from texalloc.io import write_json


@torch.no_grad()
def render_views(model,cameras,background,mult,folder,limit=None):
    folder=Path(folder);(folder/'renders').mkdir(parents=True);(folder/'gt').mkdir()
    ordered=sorted(cameras,key=lambda c:c.image_name)
    if limit is not None:ordered=ordered[:limit]
    mapping=[]
    for index,camera in enumerate(ordered):
        image=render(camera,model,background,mult,training=False)['image'].clamp(0,1)
        target=camera.original_image.cuda();name=f'{index:05d}.png'
        rgb=(image*255+.5).clamp(0,255).byte().permute(1,2,0).cpu().numpy()
        gt=(target*255+.5).clamp(0,255).byte().permute(1,2,0).cpu().numpy()
        Image.fromarray(rgb).save(folder/'renders'/name);Image.fromarray(gt).save(folder/'gt'/name)
        mapping.append(dict(file=name,camera=camera.image_name,shape=list(target.shape),
                            gt_pixel_sha256=hashlib.sha256(gt.tobytes()).hexdigest()))
    write_json(folder/'identity.json',mapping)
    return mapping
