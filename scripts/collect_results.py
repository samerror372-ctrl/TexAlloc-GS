"""Collect newly reproduced runs without filling missing cells from paper tables."""
from pathlib import Path
import argparse
import json
import math
import statistics


def collect(root):
    rows = []
    for path in sorted(Path(root).rglob('summary.json')):
        folder = path.parent
        if not (folder/'run.json').exists():
            continue
        summary = json.loads(path.read_text()); run = json.loads((folder/'run.json').read_text())
        metrics = folder/f"test/ours_{summary['steps']}/metrics.json"
        row = dict(scene=run['scene'].lower(), seed=run['seed'], N=summary['N'],
                   steps=summary['steps'], training_seconds=summary['training_seconds'],
                   mult=run['test_mult'], complete_benchmark=False)
        if metrics.exists():
            result = json.loads(metrics.read_text())
            row.update(result['means']); row['views'] = result['views']
            row['complete_benchmark'] = (
                summary.get('state') == 'complete' and summary['steps'] == 30000
                and run.get('iterations') == 30000
                and not run.get('reference_quota_preparation', False)
                and not summary.get('evaluation', {}).get('limited_for_smoke', False)
                and not summary.get('evaluation', {}).get('skipped', False)
                and run.get('train_mult') == run.get('test_mult')
            )
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args(); rows = collect(a.root)
    seen = set(); scenes = {}
    for row in rows:
        identity = (row['scene'], row['seed'])
        if identity in seen:
            raise ValueError('Duplicate scene/seed runs; collect one experiment at a time: '+str(identity))
        seen.add(identity)
        if row['complete_benchmark']:
            assert all(math.isfinite(row[k]) for k in ('PSNR','SSIM','LPIPS','N'))
            scenes.setdefault(row['scene'], []).append(row)
    statistics_by_scene = {}
    for scene, runs in scenes.items():
        statistics_by_scene[scene] = dict(runs=len(runs), metrics={
            key: dict(mean=statistics.mean(r[key] for r in runs),
                      sample_SD=statistics.stdev(r[key] for r in runs) if len(runs)>1 else None)
            for key in ('PSNR','SSIM','LPIPS','N')})
    datasets = json.loads((Path(__file__).resolve().parents[1]/'configs/benchmarks.json').read_text())
    dataset_results = {}
    for name, expected in datasets.items():
        missing = sorted(set(expected)-set(scenes))
        seed_sets = {tuple(sorted(r['seed'] for r in scenes[s])) for s in expected if s in scenes}
        complete = not missing and len(seed_sets) == 1
        dataset_results[name] = dict(complete=complete, missing_scenes=missing,
            equal_run_counts_and_seed_sets=len(seed_sets)<=1,
            means={k:statistics.mean(statistics_by_scene[s]['metrics'][k]['mean'] for s in expected)
                   for k in ('PSNR','SSIM','LPIPS','N')} if complete else None)
    result = dict(raw_runs=rows, scene_statistics=statistics_by_scene,
                  datasets=dataset_results, aggregation='views, then runs, then equal-weight scenes',
                  missing_results_not_imputed=True, N_unit='integer Gaussians')
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(f'Collected {len(rows)} runs; {len(scenes)} completed benchmark scenes.')


if __name__ == '__main__':
    main()
