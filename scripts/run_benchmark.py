"""Plan or run TexAlloc-GS sequentially over selected prepared benchmark scenes."""
from pathlib import Path
import argparse
import json
import os
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for dataset in ['mip360', 'tanks', 'deepblending']:
        p.add_argument('--'+dataset+'-root', type=Path)
    p.add_argument('--scenes', nargs='+', help='Default: all scenes with a supplied dataset root')
    p.add_argument('--seeds', nargs='+', type=int, default=[2, 3, 4])
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--images', default='images')
    p.add_argument('--resolution', type=int, default=-1)
    p.add_argument('--gpu-memory-fraction', type=float, default=.8)
    p.add_argument('--execute', action='store_true', help='Default only prints commands')
    p.add_argument('--save-ply', action='store_true')
    a = p.parse_args()
    datasets = json.loads((ROOT/'configs/benchmarks.json').read_text(encoding='utf-8'))
    known = {s for scenes in datasets.values() for s in scenes}
    if a.scenes and (set(a.scenes)-known):
        p.error('Unknown scene names: '+str(sorted(set(a.scenes)-known)))
    if len(set(a.seeds)) != len(a.seeds):
        p.error('Repeated seed IDs would address the same run directory')
    python = os.environ.get('TEXALLOC_PYTHON', sys.executable)
    plans = []
    for dataset, scenes in datasets.items():
        data = getattr(a, dataset+'_root')
        chosen = [s for s in scenes if (not a.scenes or s in a.scenes)]
        if data is None:
            if a.scenes and set(chosen).intersection(a.scenes):
                p.error('Provide --'+dataset+'-root for requested scenes')
            continue
        for scene in chosen:
            for seed in a.seeds:
                output = a.output/dataset/scene/f'seed_{seed}'
                command = [python, str(ROOT/'train.py'), '-s', str(data/scene), '-m', str(output),
                           '--scene-name', scene, '--seed', str(seed), '--images', a.images,
                           '--resolution', str(a.resolution), '--gpu-memory-fraction', str(a.gpu_memory_fraction)]
                if a.save_ply:
                    command += ['--save-ply']
                metrics = [python, str(ROOT/'metrics.py'), '--renders', str(output/'test/ours_30000')]
                plans.append((data/scene, output, command, metrics))
    if not plans:
        p.error('Provide at least one dataset root')
    for data, output, command, metrics in plans:
        print(shlex.join(command), flush=True)
        print(shlex.join(metrics), flush=True)
    if not a.execute:
        print(f'DRY RUN: {len(plans)} scene-runs; nothing was trained or created.')
        return
    # Preflight all destinations before the first training command.
    for data, output, _, _ in plans:
        if not data.is_dir():
            raise FileNotFoundError(data)
        if output.exists():
            raise FileExistsError('Refusing an existing run directory: '+str(output))
    for _, _, command, metrics in plans:
        subprocess.run(command, check=True, cwd=ROOT)
        subprocess.run(metrics, check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
