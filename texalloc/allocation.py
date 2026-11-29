"""The active U allocator: contribution-weighted texture deficits under fixed quotas."""
from pathlib import Path
import gzip
import json
import types
import torch
from texalloc.texture_evidence import TextureEvidence,tensor_hash
from texalloc.geometry import mixed_children,ranked_selection,consume_original_split_rng


class SubdivisionAllocator:
    def __init__(self,router,quotas,output,seed):
        self.router=router;self.quotas=quotas;self.output=Path(output)
        self.generator=torch.Generator(device='cuda').manual_seed(20261109+seed)
        self.last_extra=0
        self.total=dict(events=0,requested_extra_roots=0,extra_roots=0,extra_net_births=0,quota_shortfall=0)

    def begin(self):
        self.max_projected_axis=self.router.mass.new_zeros(len(self.router.rows),3)

    def observe(self,camera,positions,grid,valid,deficit,weight,projected_axes=None):
        if projected_axes is not None:
            lengths=projected_axes.norm(dim=-1)
            lengths=torch.where((weight>0)[:,None],lengths,0)
            self.max_projected_axis[positions]=torch.maximum(self.max_projected_axis[positions],lengths)

    def select(self,selected_pts_mask):
        r=self.router
        rows=selected_pts_mask[:r.n].nonzero().flatten()
        r.last_native_roots=len(rows)
        mapping=torch.full((r.n,),-1,device=rows.device,dtype=torch.long)
        mapping[r.rows]=torch.arange(len(r.rows),device=rows.device)
        positions=mapping[rows]
        if len(rows) and bool((positions<0).any()):raise AssertionError('Allocation must stay in native admission')
        mass=r.mass[positions];scores=r.under[positions]
        eligible=(mass>0)&torch.isfinite(scores)
        quota=self.quotas[str(r.step)]
        before=tensor_hash(self.generator.get_state())
        extra=ranked_selection(scores,eligible,quota,self.generator)
        actual=int(extra.sum());self.last_extra=actual
        uid=r.population.uid[rows]
        folder=self.output/'allocation_decisions';folder.mkdir(exist_ok=True)
        with gzip.open(folder/f'{r.step:05d}.pt.gz','wb',compresslevel=1) as f:
            torch.save(dict(uid=uid.cpu(),U=scores.cpu(),eligible=eligible.cpu(),extra=extra.cpu(),
                            axis=r.axes[rows].cpu(),rng_before_sha256=before,
                            rng_after_sha256=tensor_hash(self.generator.get_state())),f)
        stat=dict(step=r.step,native_roots=len(rows),available=int(eligible.sum()),requested=quota,
                  extra_roots=actual,extra_net_births=2*actual,quota_shortfall=quota-actual,
                  children=2*len(rows)+2*actual,positive_score_selected=int(((scores>0)&extra).sum()),
                  pool_uid_sha256=tensor_hash(uid[eligible]),extra_uid_sha256=tensor_hash(uid[extra]))
        with (self.output/'allocation_events.jsonl').open('a') as f:f.write(json.dumps(stat)+'\n')
        for key,amount in [('events',1),('requested_extra_roots',quota),('extra_roots',actual),
                           ('extra_net_births',2*actual),('quota_shortfall',quota-actual)]:self.total[key]+=amount
        (self.output/'allocation_summary.json').write_text(json.dumps(self.total,indent=2)+'\n')
        return rows,extra


def attach(model,cameras,cache,training,texture,quotas,output,population,extent,seed):
    router=TextureEvidence(model,cameras,cache,texture,output,population)
    router.opt=training;router.extent=float(extent)
    model._directional_moment_router=router
    allocator=SubdivisionAllocator(router,quotas,output,seed);router.allocator=allocator

    @torch.no_grad()
    def densify_and_split_texalloc(self,metric_mask,filter,N=2):
        if N!=2 or router.axes is None:raise ValueError('Expected same-event diagnosis and binary subdivisions')
        mask=torch.zeros(len(self.get_xyz),device=self.get_xyz.device,dtype=torch.bool)
        mask[:len(metric_mask)]=metric_mask&filter
        if bool(mask[router.n:].any()):raise AssertionError('New clones cannot split in the same event')
        rows,extra=allocator.select(mask)
        router.record_selected(mask)
        consume_original_split_rng(self.get_scaling[mask],N)
        axes=router.axes[rows]
        xyz,scales,sources=mixed_children(self.get_xyz[rows],self.get_scaling[rows],self._rotation[rows],axes,extra,texture['axis_fraction'])
        child_parent_rows=rows[sources]
        if not torch.isfinite(xyz).all() or not torch.isfinite(scales).all() or not (scales>0).all():raise FloatingPointError('Invalid moment children')
        self.densification_postfix(xyz,self._features_dc[child_parent_rows],self._features_rest[child_parent_rows],
                                  self._opacity[child_parent_rows],self.scaling_inverse_activation(scales),
                                  self._rotation[child_parent_rows],self.tmp_radii[child_parent_rows])
        folder=Path(output)/'allocation_lineage';folder.mkdir(exist_ok=True)
        with gzip.open(folder/f'{router.step:05d}.pt.gz','wb',compresslevel=1) as f:
            torch.save(dict(child_uid=population.uid[-len(xyz):].cpu() if len(xyz) else population.uid[:0].cpu(),
                            parent_uid=population.uid[child_parent_rows].cpu(),from_extra_root=extra[sources].cpu()),f)
        self.prune_points(torch.cat((mask,torch.zeros(len(xyz),device=mask.device,dtype=torch.bool))))

    model.densify_and_split_fastgs=types.MethodType(densify_and_split_texalloc,model)
    return router,allocator
