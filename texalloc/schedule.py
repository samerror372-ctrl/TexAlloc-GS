"""Growth events, native prune-only events and the discrete RGB intervention."""

class Schedule:
    def __init__(self,config):
        self.config=config
        self.capacity_events=frozenset(t for t in range(config['interval'],config['growth_until'],config['interval'])
                                       if t>config['growth_from'])

    def intervention(self,step):
        c=self.config
        if step>=c['growth_until']:return 0.
        events=sorted((*self.capacity_events,c['growth_until']))
        upcoming=next(t for t in events if t>=step)
        previous=max((t for t in events if t<step),default=0)
        length=upcoming-previous-min(c['clean_window'],upcoming-previous)
        offset=step-previous
        if previous and 1<=offset<=length and length>=2 and (offset==1 or step%c['weight_interval']==0):
            return (1-(offset-1)/(length-1))**2
        return 0.
