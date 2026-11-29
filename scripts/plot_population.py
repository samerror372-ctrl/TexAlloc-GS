"""Plot the every-100-step population and cumulative extra subdivisions."""
from pathlib import Path
import argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('-m','--model-path',required=True,type=Path);a=p.parse_args()
rows=[json.loads(s) for s in (a.model_path/'population.jsonl').read_text().splitlines()]
events=[json.loads(s) for s in (a.model_path/'allocation_events.jsonl').read_text().splitlines()]
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
axes[0].plot([r['step'] for r in rows],[r['N']/1e6 for r in rows]);axes[0].set(xlabel='Iteration',ylabel='Gaussians (M)')
cumulative=[];total=0
for e in events:total+=e['extra_roots'];cumulative.append(total)
axes[1].step([e['step'] for e in events],cumulative,where='post');axes[1].set(xlabel='Iteration',ylabel='Cumulative extra split parents')
for ax in axes:ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(a.model_path/'population.png',dpi=180)
