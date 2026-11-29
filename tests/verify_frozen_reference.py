"""Optional migration audit against a read-only original working tree.

The original research tree is needed only for this one-off audit, never by
training, inference, metrics or the standalone mechanism tests.
"""
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace,ModuleType
import argparse,ast,copy,hashlib,importlib.util,json,sys,time
import numpy as np
import torch
from texalloc.config import ROOT,load_config,namespace
from texalloc import density
from texalloc.geometry import mixed_children,ranked_selection
from texalloc.rgb_weight import rgb_weights,weighted_rgb_loss
from texalloc.schedule import Schedule
from texalloc.texture_evidence import deficit_tensor,choose_axes,binary_parameters_on_axis
from scene.gaussian_model import GaussianModel
from texalloc.rendering import settings
from texalloc.initialization import append_bbox
from texalloc.population import ATTRS
from utils.graphics_utils import BasicPointCloud,getProjectionMatrix
from utils.sh_utils import RGB2SH
import diff_gaussian_rasterization_v1 as raster


def code_nodes(path,names):
    tree=ast.parse(Path(path).read_text())
    return [copy.deepcopy(n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]


def load_nodes(path,names,scope):
    exec(compile(ast.fix_missing_locations(ast.Module(body=code_nodes(path,names),type_ignores=[])),str(path),'exec'),scope)
    return scope


def main(work):
    base=work/'server/studies/counter30k-U-R-local-20261127'
    source=work/'joint-v1-no-direction-20261029/method/source'
    cfg=load_config();checks={};numbers={}
    functions=['eigenvalues','deficit_tensor','choose_axes','binary_parameters_on_axis']
    scope=load_nodes(base/'tools/directional_moment.py',functions,dict(torch=torch))
    scope.update(build_rotation=__import__('utils.general_utils',fromlist=['build_rotation']).build_rotation)
    newpath=ROOT/'texalloc/texture_evidence.py'
    old={n.name:ast.dump(n) for n in code_nodes(base/'tools/directional_moment.py',functions)}
    new={n.name:ast.dump(n) for n in code_nodes(newpath,functions)}
    assert old==new
    old=code_nodes(base/'tools/entropy_split.py',['mixed_children','ranked_selection'])
    new=code_nodes(ROOT/'texalloc/geometry.py',['mixed_children','ranked_selection'])
    assert [ast.dump(x) for x in old]==[ast.dump(x) for x in new]
    checks['deficit_axis_geometry_and_topK_AST_identical']=True
    # Native VCD, growth VCP and late VCP functions remain exactly the executed
    # original formulas, rather than a second handwritten interpretation.
    t=ast.parse((work/'server_runtime/fastgs_source/scene/gaussian_model.py').read_text())
    klass=next(n for n in t.body if isinstance(n,ast.ClassDef) and n.name=='GaussianModel')
    wanted=['densify_and_clone_fastgs','densify_and_prune_fastgs','final_prune_fastgs']
    old={n.name:ast.dump(n) for n in klass.body if isinstance(n,ast.FunctionDef) and n.name in wanted}
    new={n.name:ast.dump(n) for n in code_nodes(ROOT/'texalloc/density.py',wanted)}
    assert old==new;checks['native_admission_clone_growth_and_late_pruning_AST_identical']=True
    # Exact weights/loss/image gradients over representative reliable/flat and
    # color-error inputs, including intervention amplitudes and zero response.
    old_diag=load_nodes(base/'src/v1gs/diagnostics.py',['Diagnosis','diagnose','dynamic_losses'],dict(torch=torch,dataclass=dataclass))
    original=json.loads((base/'config/P_norm.json').read_text())
    p=SimpleNamespace(**dict(original,photo_boost_scope='all',photo_weight_alignment='diagnostic',geometry_region='both'))
    gen=torch.Generator(device='cuda').manual_seed(117)
    for amplitude in [0.,.03,.5,1.]:
        for flat in [False,True]:
            target=torch.rand(3,12,13,generator=gen,device='cuda')*.1
            image=torch.rand(3,12,13,generator=gen,device='cuda')*.1;image.requires_grad_(True)
            gt=torch.rand(1,3,12,13,generator=gen,device='cuda')
            rt=torch.rand(1,3,12,13,generator=gen,device='cuda')
            ga=torch.rand(12,13,generator=gen,device='cuda')*.005
            ra=torch.rand(12,13,generator=gen,device='cuda')*.005
            if flat:ga.zero_();ra.zero_()
            diagnosis=old_diag['diagnose'](target,image,gt,rt,ga,ra,p)
            value=torch.tensor(.8,device='cuda')
            old_loss,_,old_weight=old_diag['dynamic_losses'](target,image,diagnosis,amplitude,.01,value,p)
            new_weight=rgb_weights(target,image,gt,rt,ga,ra,amplitude,cfg['rgb_weight'])
            new_loss=weighted_rgb_loss(target,image,new_weight,value)
            assert torch.equal(old_weight,new_weight) and torch.equal(old_loss,new_loss)
            g1=torch.autograd.grad(old_loss,image,retain_graph=True)[0]
            g2=torch.autograd.grad(new_loss,image)[0];assert torch.equal(g1,g2)
    checks['RGB_weights_losses_and_image_gradients_exact']=True
    # Compare all 30k steps to the active historical schedule, not just smoke events.
    from dataclasses import dataclass as dc
    old_schedule=load_nodes(base/'src/v1gs/schedule.py',['Phase','Schedule'],dict(dataclass=dc))
    sc=namespace(dict(capacity_until=15000,structure_until=27000,structure_from=500,
        interval=500,recent_window=100,recent_interval=2,intervention_interval=10))
    ref=old_schedule['Schedule'](sc,extra_prune_events=[18000,21000,24000,27000])
    new_schedule=Schedule(cfg['schedule'])
    assert ref.capacity_events==new_schedule.capacity_events
    assert all(ref.at(t).intervention==new_schedule.intervention(t) for t in range(1,30001))
    checks['full_30000_step_intervention_and_growth_schedule_exact']=True
    # One numerical-safety-aware model, with exactly the same active hybrid
    # optimizer and tensor row transactions after unused buffers are removed.
    scope={'__name__':'frozen_reference_model'}
    exec(compile((source/'scene/gaussian_model.py').read_text(),str(source/'scene/gaussian_model.py'),'exec'),scope)
    ReferenceModel=scope['GaussianModel']
    opt=namespace(cfg['training']);rng=np.random.RandomState(7)
    cloud=BasicPointCloud(points=rng.rand(24,3).astype('float32'),colors=rng.rand(24,3).astype('float32'),normals=np.zeros((24,3),dtype='float32'))
    models=[ReferenceModel(3,'hybrid'),GaussianModel(3)]
    for model in models:
        model.create_from_pcd(cloud,1.25);model.training_setup(opt)
        model.filter_3D=torch.zeros(len(model.get_xyz),1,device='cuda')
    def equal_models():
        for attr in ATTRS.values():assert torch.equal(getattr(models[0],attr),getattr(models[1],attr)),attr
        for left,right in [(models[0].optimizer,models[1].optimizer),(models[0].shoptimizer,models[1].shoptimizer)]:
            for g1,g2 in zip(left.param_groups,right.param_groups):
                assert g1['name']==g2['name'] and g1['lr']==g2['lr']
                a=left.state.get(g1['params'][0],{});b=right.state.get(g2['params'][0],{})
                assert set(a)==set(b)
                for k in a:
                    if torch.is_tensor(a[k]):assert torch.equal(a[k],b[k]),(g1['name'],k)
                    else:assert a[k]==b[k]
    equal_models()
    # Bbox initialization, including its color, 0.05 opacity and exact order.
    tree=ast.parse((source/'train.py').read_text())
    f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='training')
    bbox=next(n for n in f.body if isinstance(n,ast.If) and ast.unparse(n.test)=='opt.sample_bbox_faces')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[bbox],type_ignores=[])),'frozen_bbox','exec'),
         dict(torch=torch,time=time,RGB2SH=RGB2SH,gaussians=models[0],opt=SimpleNamespace(sample_bbox_faces=True)))
    append_bbox(models[1]);equal_models()
    for step in [1,1000,14999,15000,20000,30000]:
        for model in models:model.update_learning_rate(step)
        equal_models()
    checks['SfM_bbox_initialization_and_full_LR_schedule_exact']=True
    for model in models:
        for attr in ATTRS.values():getattr(model,attr).grad=torch.full_like(getattr(model,attr),.001)
        model.optimizer.step();model.optimizer.zero_grad(set_to_none=True)
        model.shoptimizer.step(torch.ones(len(model.get_xyz),device='cuda',dtype=torch.bool),len(model.get_xyz))
        model.shoptimizer.zero_grad(set_to_none=True)
    equal_models()
    for model in models:
        rows=torch.tensor([0,3,9],device='cuda')
        model.densification_postfix(model._xyz[rows],model._features_dc[rows],model._features_rest[rows],
            model._opacity[rows],model._scaling[rows],model._rotation[rows],torch.zeros(3,device='cuda'),torch.zeros(3,1,device='cuda'))
    equal_models()
    for model in models:model.prune_points(torch.arange(len(model.get_xyz),device='cuda')%7==0)
    equal_models()
    for model in models:model.reset_opacity(.1)
    equal_models();checks['Adam_AMSGrad_sparse_SH_append_prune_and_opacity_reset_exact']=True
    for model in models:
        model._opacity.data.fill_(model.inverse_opacity_activation(torch.tensor(.2,device='cuda')))
        model._opacity.data[:3]=model.inverse_opacity_activation(torch.tensor(.01,device='cuda'))
        density.final_prune_fastgs(model,.1,torch.linspace(0,1,len(model.get_xyz),device='cuda'))
    equal_models();checks['late_prune_removes_identical_parameters_and_moments']=True
    # Run original and newly rebuilt CUDA rasterizers on the SAME parameters.
    oldpkg=work/'server_runtime/native/extension_packages/diff_gaussian_rasterization_v1'
    spec=importlib.util.spec_from_file_location('_frozen_raster',oldpkg/'__init__.py',submodule_search_locations=[str(oldpkg)])
    reference=importlib.util.module_from_spec(spec);sys.modules[spec.name]=reference;spec.loader.exec_module(reference)
    camera=SimpleNamespace(image_height=32,image_width=48,FoVx=1.,FoVy=.8,
        world_view_transform=torch.eye(4,device='cuda'),
        full_proj_transform=getProjectionMatrix(.01,100.,1.,.8).T.cuda(),camera_center=torch.zeros(3,device='cuda'))
    xyz=torch.rand(64,3,generator=gen,device='cuda')-.5;xyz[:,2]+=3
    raw=dict(means3D=xyz,dc=torch.rand(64,1,3,generator=gen,device='cuda'),
        shs=torch.rand(64,15,3,generator=gen,device='cuda')*.01,
        opacities=torch.ones(64,1,device='cuda')*.3,scales=torch.ones(64,3,device='cuda')*.12,
        rotations=torch.tensor([[1.,0.,0.,0.]],device='cuda').repeat(64,1))
    outputs=[];gradients=[];stats=[]
    for module in [reference,raster]:
        tape={};cfg_render=settings(camera,torch.zeros(3,device='cuda'),.5,metadata=True,tape=tape)._replace(sh_degree=3)
        config=module.GaussianRasterizationSettings(**cfg_render._asdict())
        kwargs={k:v.clone().requires_grad_(True) for k,v in raw.items()}
        kwargs['means2D']=torch.zeros(64,4,device='cuda',requires_grad=True)
        output=module.GaussianRasterizer(config)(**kwargs)
        output[0].square().mean().backward()
        outputs.append([v.detach() for v in [output[0],output[1],output[3]]])
        gradients.append({k:v.grad.clone() for k,v in kwargs.items()})
        stats.append(module.replay_joint(tape,torch.ones(32,48,device='cuda'),torch.zeros(32,48,device='cuda')))
    for a,b in zip(*outputs):assert torch.allclose(a,b,atol=1e-6,rtol=1e-5)
    numbers['render_RGB_max_abs_difference']=float((outputs[0][0]-outputs[1][0]).abs().max())
    numbers['replay_max_abs_difference']=float((stats[0]-stats[1]).abs().max())
    assert torch.allclose(stats[0],stats[1],atol=1e-5,rtol=1e-4)
    differences={}
    for k in gradients[0]:
        assert torch.allclose(gradients[0][k],gradients[1][k],atol=2e-5,rtol=1e-4),k
        differences[k]=float((gradients[0][k]-gradients[1][k]).abs().max())
    numbers['gradient_max_abs_differences']=differences
    checks['rebuilt_rasterizer_forward_backward_metadata_and_replay_match']=True
    record=dict(passed=all(checks.values()),checks=checks,numerical_differences=numbers,
        scope='Same-input formula/optimizer/backend migration checks plus full schedule; not a full30k quality reproduction',
        source_hashes={str(p.relative_to(work)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [base/'tools/directional_moment.py',base/'tools/entropy_split.py',base/'src/v1gs/diagnostics.py',
                      base/'src/v1gs/schedule.py',source/'scene/gaussian_model.py']})
    (ROOT/'validation/reference-equivalence.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-work',required=True,type=Path)
    main(p.parse_args().reference_work)
