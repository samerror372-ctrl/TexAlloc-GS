"""Audit a real short run, model reload and optional frozen-run input alignment."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json
import numpy as np
from PIL import Image
import torch
from texalloc.config import ROOT,load_config
from texalloc.io import write_json
from texalloc.schedule import Schedule
from texalloc.geometry import ranked_selection


def read(path):return json.loads(Path(path).read_text())


def audit(output,reload=None,reference=None,record=None):
    out=Path(output);summary=read(out/'summary.json');cfg=read(out/'config.json')
    assert summary['state']=='complete' and all(read(out/'finite_audit.json').values())
    steps=summary['steps'];schedule=Schedule(cfg['schedule']);expected=[t for t in sorted(schedule.capacity_events) if t<=steps]
    assert read(out/'actual_schedule.json')['main']==expected
    rows=[json.loads(s) for s in (out/'population.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(100,steps+1,100))
    assert summary['N']==rows[-1]['N']
    events=[json.loads(s) for s in (out/'allocation_events.jsonl').read_text().splitlines()]
    assert [r['step'] for r in events]==expected
    gen=torch.Generator(device='cuda').manual_seed(20261109+read(out/'run.json')['seed'])
    executed=0
    for e in events:
        with gzip.open(out/f"allocation_decisions/{e['step']:05d}.pt.gz",'rb') as f:d=torch.load(f,map_location='cpu')
        predicted=ranked_selection(d['U'].cuda(),d['eligible'].cuda(),e['requested'],gen).cpu()
        assert torch.equal(predicted,d['extra'])
        assert not (d['extra']&~d['eligible']).any()
        assert e['extra_roots']==min(e['requested'],e['available'])
        assert e['children']==2*e['native_roots']+2*e['extra_roots']
        with gzip.open(out/f"allocation_lineage/{e['step']:05d}.pt.gz",'rb') as f:lineage=torch.load(f,map_location='cpu')
        parent,counts=torch.unique(lineage['parent_uid'],return_counts=True);order=torch.argsort(d['uid'])
        assert torch.equal(parent,d['uid'][order]) and torch.equal(counts,2+2*d['extra'][order].long())
        executed+=e['extra_roots']
    assert executed==summary['allocation']['extra_roots']
    dynamic=[json.loads(s) for s in (out/'dynamic_rgb.jsonl').read_text().splitlines()]
    assert dynamic
    for r in dynamic:
        assert r['amplitude']==schedule.intervention(r['step']) and r['amplitude']>0
        assert abs(r['mean_weight']-1)<1e-5
    cameras=[json.loads(s) for s in (out/'score_views.jsonl').read_text().splitlines()]
    assert all(r['views']==10 and len(r['cameras'])==10 for r in cameras)
    result=dict(passed=True,steps=steps,N=summary['N'],growth_events=expected,
        requested_extra_parents=summary['allocation']['requested_extra_roots'],executed_extra_parents=executed,
        quota_shortfall=summary['allocation']['quota_shortfall'],population_records=len(rows),
        selection_replay_matches=True,original_parent_lineage_two_or_four_children=True,
        dynamic_RGB_window_and_mean_weight_valid=True,native_optimizer_population_ledger_valid=True,
        full_scene_quality_reproduction_claimed=False)
    evaldir=out/'test'/f'ours_{steps}'
    if (evaldir/'metrics.json').exists():
        metrics=read(evaldir/'metrics.json');assert all(np.isfinite(v) for v in metrics['means'].values())
        result['metric_smoke']=dict(views=metrics['views'],finite=True,benchmark_result=False)
    if reload:
        reload=Path(reload)
        assert read(evaldir/'identity.json')==read(reload/'identity.json')
        for p in (evaldir/'renders').glob('*.png'):
            assert np.array_equal(np.asarray(Image.open(p)),np.asarray(Image.open(reload/'renders'/p.name)))
        result['model_reload_renders_byte_identical']=True
    if reference:
        ref=Path(reference)
        assert read(out/'initialization.json')==read(ref/'initialization.json')
        assert (out/'training_camera_sequence.csv').read_bytes()==(ref/'training_camera_sequence.csv').read_bytes()
        assert (out/'score_views.jsonl').read_bytes()==(ref/'score_views.jsonl').read_bytes()
        def rates(path):
            with (path/'learning_rates.csv').open() as f:return [{k:v for k,v in row.items() if k!='N'} for row in csv.DictReader(f)]
        assert rates(out)==rates(ref)
        original=read(ref/'actual_recipe.json')
        assert all(original[k]==v for k,v in cfg['training'].items())
        result['frozen_run_initialization_camera_scoring_LR_and_training_parameters_identical']=True
        result['separate_CUDA_training_trajectory_equality_required']=False
    write_json(record or ROOT/'validation/smoke-audit.json',result)
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--reload',type=Path);p.add_argument('--reference-output',type=Path);p.add_argument('--record',type=Path)
    a=p.parse_args();audit(a.output,a.reload,a.reference_output,a.record)
