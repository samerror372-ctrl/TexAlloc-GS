"""UIDs and population accounting only; no unused lifetime or merge controller."""
import inspect
import torch

ATTRS={'xyz':'_xyz','f_dc':'_features_dc','f_rest':'_features_rest',
       'scaling':'_scaling','rotation':'_rotation','opacity':'_opacity'}


class Population:
    def __init__(self,model):
        self.model=model
        self.uid=torch.arange(len(model.get_xyz),device='cuda',dtype=torch.long)
        self.next_uid=len(self.uid)
        self.total=dict(clone_children=0,split_children=0,split_parents=0,pruned=0)
        postfix=model.densification_postfix;prune=model.prune_points

        def append(*args,**kwargs):
            caller=inspect.currentframe().f_back.f_code.co_name
            added=len(args[0]);result=postfix(*args,**kwargs)
            self.uid=torch.cat((self.uid,torch.arange(self.next_uid,self.next_uid+added,device=self.uid.device)))
            self.next_uid+=added
            self.total['clone_children' if 'clone' in caller else 'split_children']+=added
            return result

        def remove(mask):
            caller=inspect.currentframe().f_back.f_code.co_name
            amount=int(mask.sum());result=prune(mask)
            self.uid=self.uid[~mask]
            self.total['split_parents' if 'densify_and_split' in caller else 'pruned']+=amount
            return result

        model.densification_postfix=append;model.prune_points=remove

    def __len__(self):return len(self.model.get_xyz)

    def assert_consistent(self):
        n=len(self)
        assert len(self.uid)==n
        for name in ATTRS.values():assert len(getattr(self.model,name))==n,name
        for name in ['xyz_gradient_accum','xyz_gradient_accum_abs','denom','max_radii2D','filter_3D']:
            assert len(getattr(self.model,name))==n,name
        for opt in [self.model.optimizer,self.model.shoptimizer]:
            for group in opt.param_groups:
                p=group['params'][0]
                assert p is getattr(self.model,ATTRS[group['name']])
                for name,value in opt.state.get(p,{}).items():
                    if torch.is_tensor(value) and value.ndim>0:assert len(value)==n,name
