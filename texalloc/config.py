"""The active TexAlloc-GS recipe; no research-controller or ablation switches."""
from pathlib import Path
from types import SimpleNamespace
import json

ROOT=Path(__file__).resolve().parents[1]


def load_config(path=None):
    path=Path(path) if path else ROOT/'configs/texalloc.json'
    value=json.loads(path.read_text())
    required={'training','texture','rgb_weight','schedule'}
    if set(value)!=required:raise ValueError('Expected the four active configuration sections')
    t=value['training'];s=value['schedule']
    if not (t['iterations']>s['growth_until']>s['growth_from']):raise ValueError('Invalid training schedule')
    if t['mult']<=0 or t['batch_size']<1:raise ValueError('Invalid rendering or batch setting')
    if t['scale_rotation_scheduler'] is not True:raise ValueError('This preset retains the executed LR schedule')
    if any(x>=t['iterations'] for x in s['late_prune_steps']):raise ValueError('Invalid prune-only event')
    return value


def namespace(value):return SimpleNamespace(**value)
