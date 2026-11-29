"""Exercise release tooling without CUDA, datasets, network or training."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from release_files import source_files
from collect_results import collect


class ReleaseToolTests(unittest.TestCase):
    def test_plan_covers_13_scenes_without_creating_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'new_runs'
            p = subprocess.run([sys.executable, str(ROOT/'scripts/run_benchmark.py'),
                                '--mip360-root', 'data/mip360', '--tanks-root', 'data/tandt',
                                '--deepblending-root', 'data/db', '--output', str(output)],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn('39 scene-runs', p.stdout)
            self.assertFalse(output.exists())

    def test_invalid_requests_fail_before_training(self):
        for extra in [['--seeds', '2', '2'], ['--scenes', 'missing_scene'],
                      ['--scenes', 'truck']]:
            p = subprocess.run([sys.executable, str(ROOT/'scripts/run_benchmark.py'),
                                '--mip360-root', 'data/mip360', '--output', 'unused']+extra,
                               capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)

    def test_source_policy_excludes_models_and_local_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in ['train.py', 'texalloc/scoring.py', '.github/workflows/source.yml',
                        '.runtime/site-packages/native.so', 'outputs/run/model.pt.gz',
                        'validation/counter_smoke/input.ply', 'private/passwords.txt']:
                path = root/rel; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('x')
            actual = {p.relative_to(root).as_posix() for p in source_files(root)}
            self.assertEqual(actual, {'train.py', 'texalloc/scoring.py', '.github/workflows/source.yml'})

    def test_short_or_limited_runs_cannot_enter_benchmark_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'counter'; folder.mkdir()
            run = dict(scene='counter', seed=2, iterations=30000, test_mult=.5,
                       train_mult=.5, reference_quota_preparation=False)
            summary = dict(steps=1600, N=250000, training_seconds=10., state='complete',
                           evaluation=dict(limited_for_smoke=True))
            (folder/'run.json').write_text(json.dumps(run))
            (folder/'summary.json').write_text(json.dumps(summary))
            metrics = folder/'test/ours_1600'; metrics.mkdir(parents=True)
            (metrics/'metrics.json').write_text(json.dumps(dict(views=2,means=dict(PSNR=20., SSIM=.7, LPIPS=.3))))
            self.assertFalse(collect(Path(tmp))[0]['complete_benchmark'])
            summary.update(steps=30000, evaluation=dict(limited_for_smoke=False))
            (folder/'summary.json').write_text(json.dumps(summary))
            metrics.rename(folder/'test/ours_30000')
            self.assertTrue(collect(Path(tmp))[0]['complete_benchmark'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
