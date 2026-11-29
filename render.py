"""Render a trained TexAlloc-GS model with its saved training mult."""
from pathlib import Path
import argparse
import torch
from arguments import ModelParams
from scene import Scene
from texalloc.io import load_model
from texalloc.evaluation import render_views


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('-s','--source-path',required=True,type=Path)
    p.add_argument('-m','--model-path',required=True,type=Path)
    p.add_argument('-o','--output',required=True,type=Path)
    p.add_argument('--split',choices=['train','test'],default='test')
    p.add_argument('-r','--resolution',type=int,default=-1);p.add_argument('--images',default='images')
    p.add_argument('--limit-views',type=int);p.add_argument('--save-ply',type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Preserve existing renders')
    model,cfg=load_model(a.model_path/'model.pt.gz')
    dataset=ModelParams(str(a.source_path.resolve()),str(a.model_path),resolution=a.resolution,images=a.images)
    scene=Scene(dataset,model,shuffle=False)
    cameras=scene.getTrainCameras() if a.split=='train' else scene.getTestCameras()
    render_views(model,cameras,torch.zeros(3,device='cuda'),cfg['training']['mult'],a.output,a.limit_views)
    if a.save_ply:model.save_ply(str(a.save_ply))


if __name__=='__main__':main()
