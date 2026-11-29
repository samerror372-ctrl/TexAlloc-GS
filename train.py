"""Single-method TexAlloc-GS training on a COLMAP scene."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import time
import types
import numpy as np
import torch
from fused_ssim import fused_ssim
from arguments import ModelParams
from scene import Scene
from scene.gaussian_model import GaussianModel
from texalloc import density
from texalloc.allocation import attach
from texalloc.cache import TextureCache
from texalloc.config import ROOT,load_config,namespace
from texalloc.initialization import append_bbox
from texalloc.io import save_model,tensor_hash,write_json
from texalloc.population import Population,ATTRS
from texalloc.rendering import render,optimizer_step
from texalloc.rgb_weight import rgb_weights,weighted_rgb_loss
from texalloc.sampler import CoverageSampler
from texalloc.schedule import Schedule
from texalloc.scoring import scores
from texalloc.texture import describe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('-s','--source-path',required=True,type=Path)
    p.add_argument('-m','--model-path',required=True,type=Path)
    p.add_argument('--config',type=Path,default=ROOT/'configs/texalloc.json')
    p.add_argument('--scene-name');p.add_argument('--quota-file',type=Path)
    p.add_argument('--reference-quota-output',type=Path,help='Prepare the necessary no-extra reference trajectory for a new scene')
    p.add_argument('--seed',type=int,default=2);p.add_argument('--stop-at',type=int)
    p.add_argument('--texture-cache',type=Path);p.add_argument('-r','--resolution',type=int,default=-1)
    p.add_argument('--images',default='images');p.add_argument('--save-ply',action='store_true')
    p.add_argument('--skip-render',action='store_true');p.add_argument('--limit-test-views',type=int)
    p.add_argument('--gpu-memory-fraction',type=float,default=.8,help='Allocator limit only; no population cap')
    a=p.parse_args();out=a.model_path.resolve()
    if out.exists():raise FileExistsError('Refuse to overwrite an existing run: '+str(out))
    if not a.source_path.is_dir():raise FileNotFoundError(a.source_path)
    cfg=load_config(a.config);opt=namespace(cfg['training']);schedule=Schedule(cfg['schedule'])
    steps=opt.iterations if a.stop_at is None else a.stop_at
    if not 1<=steps<=opt.iterations:raise ValueError('stop-at must lie inside the unchanged full training schedule')
    name=a.scene_name or a.source_path.name
    quota_file=a.quota_file or ROOT/'configs/quotas'/f'{name.lower()}.json'
    if a.reference_quota_output:
        quotas={str(t):0 for t in schedule.capacity_events}
    elif quota_file.exists():quotas=json.loads(quota_file.read_text())
    else:raise ValueError('Provide a frozen --quota-file or first prepare --reference-quota-output')
    expected={str(t) for t in schedule.capacity_events}
    if set(quotas)!=expected or any(type(v) is not int or v<0 for v in quotas.values()):raise ValueError('Invalid complete per-event quota schedule')
    out.mkdir(parents=True)
    torch.set_num_threads(4);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    np.random.seed(a.seed);random.seed(a.seed)
    free,total=torch.cuda.mem_get_info()
    fraction=min(a.gpu_memory_fraction,(free-1024**3)/total)
    if not 0<fraction<=1:raise RuntimeError('Insufficient free VRAM reserve')
    torch.cuda.set_per_process_memory_fraction(fraction,0)
    write_json(out/'config.json',cfg);write_json(out/'quotas.json',quotas)
    write_json(out/'run.json',dict(scene=name,source_path=str(a.source_path.resolve()),seed=a.seed,
        iterations=opt.iterations,stop_at=steps,batch_size=opt.batch_size,train_mult=opt.mult,test_mult=opt.mult,
        initialization='all SfM points plus1536 bbox surface points',allocator_fraction=fraction,
        topology_after_complete_batch_optimizer=True,density_gradient='unweighted; all four screen channels; both batch views',
        sparse_visibility='union of both views',final_iteration_optimizer_update=False,
        reference_quota_preparation=bool(a.reference_quota_output)))
    dataset=ModelParams(str(a.source_path.resolve()),str(out),images=a.images,resolution=a.resolution)
    model=GaussianModel(3);scene=Scene(dataset,model)
    if len(scene.getTrainCameras())<10:raise ValueError('The frozen ten-view scoring protocol requires at least10 training views')
    model.training_setup(opt);append_bbox(model);model.filter_3D=torch.zeros(len(model.get_xyz),1,device='cuda')
    for method in ['densify_and_clone_fastgs','densify_and_prune_fastgs','final_prune_fastgs']:
        setattr(model,method,types.MethodType(getattr(density,method),model))
    population=Population(model);initial=len(population)
    write_json(out/'initialization.json',dict(N=initial,parameters={k:tensor_hash(getattr(model,v)) for k,v in ATTRS.items()},
        optimizer_groups=[dict(name=g['name'],lr=g['lr'],eps=g.get('eps'),amsgrad=g.get('amsgrad',False))
                          for optim in [model.optimizer,model.shoptimizer] for g in optim.param_groups],
        cameras=[c.image_name for c in scene.getTrainCameras()]))
    cameras=scene.getTrainCameras();cache=TextureCache(a.texture_cache or out/'texture_cache',cameras)
    router,allocator=attach(model,cameras,cache,opt,cfg['texture'],quotas,out,population,scene.cameras_extent,a.seed)
    sampler=CoverageSampler(list(range(len(cameras))),a.seed)
    score_rng=torch.Generator().manual_seed(79341+a.seed)
    background=torch.zeros(3,device='cuda');history=[];events=[];reference={};start=time.monotonic()
    actual=dict(main=[],late_prune=[],opacity_reset=[])
    with (out/'training_camera_sequence.csv').open('w',newline='') as sf,(out/'learning_rates.csv').open('w',newline='') as lf:
        sw=csv.writer(sf);sw.writerow(['iteration','batch_index','camera'])
        lw=csv.writer(lf);lw.writerow(['iteration','N','xyz','scaling','rotation','opacity','f_dc','f_rest'])
        for step in range(1,steps+1):
            model.update_learning_rate(step)
            if step%1000==0:model.oneupSHdegree()
            union=torch.zeros(len(population),device='cuda',dtype=torch.bool)
            radii_max=torch.zeros(len(population),device='cuda',dtype=torch.int32)
            amplitude=schedule.intervention(step);losses=[];raw_losses=[]
            for bi,ci in enumerate(sampler.draw(opt.batch_size)):
                camera=cameras[ci];sw.writerow([step,bi,camera.image_name])
                result=render(camera,model,background,opt.mult)
                image=result['image'];target=camera.original_image.cuda()
                ssim=fused_ssim(image[None],target[None])
                ordinary=.8*(image-target).abs().mean()+.2*(1-ssim)+2*(image-target).square().mean()
                raw_losses.append(float(ordinary.detach()));screen_gradient=None
                if amplitude:
                    gt,ga=cache.get(ci)
                    with torch.no_grad():rt,ra=describe(image[None],levels=4)
                    weight=rgb_weights(target,image,gt,rt,ga,ra[0],amplitude,cfg['rgb_weight'])
                    if step<cfg['schedule']['growth_until']:
                        screen_gradient=torch.autograd.grad(ordinary,result['viewspace'],retain_graph=True)[0].detach()
                        result['viewspace'].grad=None
                    photo=weighted_rgb_loss(target,image,weight,ssim);photo.backward()
                    with (out/'dynamic_rgb.jsonl').open('a') as f:
                        f.write(json.dumps(dict(step=step,camera=camera.image_name,amplitude=amplitude,
                            mean_weight=float(weight.mean()),min_weight=float(weight.min()),max_weight=float(weight.max()),
                            weighted_signed_norm=float(result['viewspace'].grad[:,:2].norm()),
                            unweighted_signed_norm=float(screen_gradient[:,:2].norm()),
                            unweighted_absolute_norm=float(screen_gradient[:,2:].norm())))+'\n')
                    del gt,ga,rt,ra,weight
                else:photo=ordinary;photo.backward()
                if screen_gradient is not None:result['viewspace'].grad=screen_gradient
                losses.append(float(photo.detach()))
                with torch.no_grad():
                    visible=result['radii']>0;union|=visible;radii_max=torch.maximum(radii_max,result['radii'])
                    if step<cfg['schedule']['growth_until']:
                        model.max_radii2D[visible]=torch.maximum(model.max_radii2D[visible],result['radii'][visible].float())
                        model.add_densification_stats(result['viewspace'],visible)
                del result,image,target,ssim,ordinary,photo,screen_gradient
            if step<opt.iterations:optimizer_step(model,union)
            else:model.optimizer.zero_grad(set_to_none=True);model.shoptimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                before=len(population)
                if step in schedule.capacity_events:
                    importance,prune=scores(cameras,model,background,opt,score_rng,out/'score_views.jsonl',step)
                    model.densify_and_prune_fastgs(20 if step>opt.opacity_reset_interval else None,.1,
                        scene.cameras_extent,radii_max,opt,importance,prune)
                    for key in ['xyz_gradient_accum','xyz_gradient_accum_abs','denom','max_radii2D']:getattr(model,key).zero_()
                    actual['main'].append(step)
                    if a.reference_quota_output:
                        reference[str(step)]=int(router.last_native_roots)//20
                if step in cfg['schedule']['late_prune_steps']:
                    _,prune=scores(cameras,model,background,opt,score_rng,out/'score_views.jsonl',step)
                    model.final_prune_fastgs(.1,prune);actual['late_prune'].append(step)
                if step<cfg['schedule']['growth_until'] and step%opt.opacity_reset_interval==0:
                    model.reset_opacity(opt.opacity_reset_decay);actual['opacity_reset'].append(step)
                if step in schedule.capacity_events or step in cfg['schedule']['late_prune_steps']:
                    population.assert_consistent()
                    event=dict(step=step,before=before,after=len(population),native=population.total.copy())
                    events.append(event)
                    with (out/'structure_events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                if step%100==0:
                    expected=initial+population.total['clone_children']+population.total['split_children']-population.total['split_parents']-population.total['pruned']
                    if expected!=len(population):raise AssertionError('Population ledger mismatch')
                    row=dict(step=step,N=len(population),loss=sum(losses)/len(losses),raw_loss=sum(raw_losses)/len(raw_losses),
                             seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),native=population.total.copy())
                    history.append(row);write_json(out/'status.json',row)
                    with (out/'population.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    groups={g['name']:g for optim in [model.optimizer,model.shoptimizer] for g in optim.param_groups}
                    lw.writerow([step,len(population),*[groups[k]['lr'] for k in ['xyz','scaling','rotation','opacity','f_dc','f_rest']]])
                    sf.flush();lf.flush();print(json.dumps(row),flush=True)
    elapsed=time.monotonic()-start
    finite={k:bool(torch.isfinite(getattr(model,v)).all()) for k,v in ATTRS.items()}
    if not all(finite.values()):raise FloatingPointError('Nonfinite model parameters')
    write_json(out/'finite_audit.json',finite);write_json(out/'actual_schedule.json',actual)
    save_model(out/'model.pt.gz',model,cfg)
    if a.save_ply:model.save_ply(str(out/'point_cloud.ply'))
    if a.reference_quota_output:write_json(a.reference_quota_output,reference)
    evaluation=dict(skipped=True)
    if not a.skip_render:
        from texalloc.evaluation import render_views
        folder=out/'test'/f'ours_{steps}'
        mapping=render_views(model,scene.getTestCameras(),background,opt.mult,folder,a.limit_test_views)
        evaluation=dict(views=len(mapping),mult=opt.mult,limited_for_smoke=a.limit_test_views is not None)
    write_json(out/'summary.json',dict(state='complete',steps=steps,N=len(population),initial_N=initial,
        training_seconds=elapsed,records=history,events=events,native=population.total,allocation=allocator.total,evaluation=evaluation))
    print('TRAINING_COMPLETE',out,flush=True)


if __name__=='__main__':main()
