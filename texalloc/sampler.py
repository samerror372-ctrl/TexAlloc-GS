import torch


class CoverageSampler:
    """One permutation per epoch; finish it even across a batch boundary.

    Each aligned N-image epoch covers the training set. Arbitrary rolling gaps
    are bounded by 2N-1, not N. Clock counts images rather than optimizer steps.
    """
    def __init__(self,camera_ids,seed=0):
        if not camera_ids or len(set(camera_ids))!=len(camera_ids):raise ValueError('Camera IDs must be unique/nonempty')
        self.camera_ids=list(camera_ids)
        self.generator=torch.Generator().manual_seed(seed)
        self.order=[];self.cursor=0;self.epoch=0;self.draws=0

    def draw(self,batch=1):
        if type(batch) is not int or batch<1:raise ValueError('Invalid batch')
        result=[]
        for _ in range(batch):
            if self.cursor==len(self.order):
                self.order=torch.randperm(len(self.camera_ids),generator=self.generator).tolist()
                self.cursor=0;self.epoch+=1
            result.append(self.camera_ids[self.order[self.cursor]])
            self.cursor+=1;self.draws+=1
        return result

    def state_dict(self):
        return dict(camera_ids=self.camera_ids.copy(),order=self.order.copy(),cursor=self.cursor,
                    epoch=self.epoch,draws=self.draws,rng=self.generator.get_state())

    def load_state_dict(self,state):
        if state['camera_ids']!=self.camera_ids:raise ValueError('Camera IDs/order changed at resume')
        order=state['order']
        if order and sorted(order)!=list(range(len(self.camera_ids))):raise ValueError('Invalid saved permutation')
        if not 0<=state['cursor']<=len(order):raise ValueError('Invalid sampler cursor')
        self.order=order.copy();self.cursor=state['cursor'];self.epoch=state['epoch'];self.draws=state['draws']
        self.generator.set_state(state['rng'].cpu())
