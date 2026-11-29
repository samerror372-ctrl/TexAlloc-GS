from pathlib import Path
import gzip
import hashlib
import json
import torch
from texalloc.population import ATTRS


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def tensor_hash(value):
    tensor=value.detach().cpu().contiguous();digest=hashlib.sha256()
    digest.update(str(tensor.dtype).encode('ascii'))
    digest.update(json.dumps(list(tensor.shape)).encode('ascii'))
    digest.update(tensor.numpy().tobytes(order='C'))
    return digest.hexdigest()


def save_model(path,model,config):
    payload=dict(parameters={k:getattr(model,a).detach().cpu() for k,a in ATTRS.items()},
                 active_sh_degree=model.active_sh_degree,max_sh_degree=model.max_sh_degree,
                 spatial_lr_scale=model.spatial_lr_scale,config=config)
    path=Path(path)
    with gzip.open(path,'wb',compresslevel=1) as f:torch.save(payload,f)
    with gzip.open(path,'rb') as f:restored=torch.load(f,map_location='cpu')
    assert all(torch.equal(payload['parameters'][k],restored['parameters'][k]) for k in ATTRS)


def load_model(path):
    from scene.gaussian_model import GaussianModel
    with gzip.open(path,'rb') as f:payload=torch.load(f,map_location='cpu')
    model=GaussianModel(payload['max_sh_degree'])
    for key,value in payload['parameters'].items():setattr(model,ATTRS[key],torch.nn.Parameter(value.cuda()))
    model.active_sh_degree=payload['active_sh_degree'];model.spatial_lr_scale=payload['spatial_lr_scale']
    model.filter_3D=torch.zeros(len(model.get_xyz),1,device='cuda')
    return model,payload['config']
