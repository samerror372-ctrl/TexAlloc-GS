"""Shared PNG-space PSNR, SSIM and VGG-LPIPS evaluation."""
from pathlib import Path
import argparse
import json
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from tqdm import tqdm
from utils.image_utils import psnr
from utils.loss_utils import ssim
from lpipsPyTorch import lpips
from texalloc.io import write_json


@torch.no_grad()
def evaluate(folder):
    folder=Path(folder);values={k:[] for k in ['PSNR','SSIM','LPIPS']};per_view={k:{} for k in values}
    names=sorted(p.name for p in (folder/'renders').glob('*.png'))
    if not names:raise ValueError('No PNG renders in '+str(folder))
    for name in tqdm(names,desc='Evaluating'):
        with Image.open(folder/'renders'/name) as im:render=tf.to_tensor(im).unsqueeze(0)[:,:3].cuda()
        with Image.open(folder/'gt'/name) as im:target=tf.to_tensor(im).unsqueeze(0)[:,:3].cuda()
        scores=dict(PSNR=psnr(render,target),SSIM=ssim(render,target),LPIPS=lpips(render,target,net_type='vgg'))
        for key,value in scores.items():
            values[key].append(value.item());per_view[key][name]=value.item()
    means={key:torch.tensor(samples).mean().item() for key,samples in values.items()}
    write_json(folder/'metrics.json',dict(views=len(names),means=means,per_view=per_view,
        protocol='PNG rounding before PSNR/SSIM/VGG-LPIPS; view arithmetic mean'))
    print(f"PSNR {means['PSNR']:.2f} | SSIM {means['SSIM']:.3f} | LPIPS {means['LPIPS']:.3f}")
    return means


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--renders',required=True,type=Path)
    evaluate(p.parse_args().renders)
