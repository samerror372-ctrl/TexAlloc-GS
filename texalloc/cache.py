"""Identity-checked RGB texture data cache, computed lazily for arbitrary scenes."""
from pathlib import Path
import hashlib
import json
import torch
from texalloc.texture import describe


class TextureCache:
    def __init__(self,folder,cameras):
        self.folder=Path(folder);self.cameras=cameras;self.checked=set()
        legacy=self.folder/'identity.json'
        self.legacy={v['name']:(i,v) for i,v in enumerate(json.loads(legacy.read_text()))} if legacy.exists() else None
        self.folder.mkdir(parents=True,exist_ok=True)

    @torch.no_grad()
    def get(self,index):
        camera=self.cameras[index]
        raw_hash=hashlib.sha256(camera.original_image.numpy().tobytes()).hexdigest()
        if self.legacy is not None:
            i,item=self.legacy[camera.image_name]
            assert item['shape']==list(camera.original_image.shape) and item['sha256']==raw_hash
            tensor,amp=torch.load(self.folder/f'{i:04d}.pt',map_location='cpu')
            return tensor.cuda(),amp[0].cuda()
        key=hashlib.sha256((camera.image_name+raw_hash).encode()).hexdigest()
        path=self.folder/(key+'.pt')
        if path.exists():
            item=torch.load(path,map_location='cpu')
            assert item['pixel_sha256']==raw_hash and item['descriptor']=='four-scale-rgb-v1'
            return item['tensor'].cuda(),item['amplitude'][0].cuda()
        tensor,amp=describe(camera.original_image.cuda()[None],levels=4)
        item=dict(tensor=tensor.cpu(),amplitude=amp.cpu(),pixel_sha256=raw_hash,
                  image_name=camera.image_name,descriptor='four-scale-rgb-v1')
        tmp=path.with_suffix('.pt.tmp');torch.save(item,tmp);tmp.replace(path)
        return tensor,amp[0]
