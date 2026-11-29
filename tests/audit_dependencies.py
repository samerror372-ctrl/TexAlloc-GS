"""Check that the retained method imports only this repository's project code."""
from pathlib import Path
import importlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    project = ['train', 'render', 'metrics', 'texalloc', 'scene', 'arguments',
               'stable_filter_math', 'lpipsPyTorch']
    project += ['texalloc.' + p.stem for p in sorted((ROOT / 'texalloc').glob('*.py'))
                if p.stem != '__init__']
    for name in project:
        importlib.import_module(name)
    own_prefixes = ('texalloc', 'scene', 'utils', 'arguments', 'lpipsPyTorch')
    locations = {}
    for name, module in list(sys.modules.items()):
        if name in project or name.split('.')[0] in own_prefixes:
            location = getattr(module, '__file__', None)
            if location:
                path = Path(location).resolve()
                assert path.is_relative_to(ROOT), (name, path)
                locations[name] = path.relative_to(ROOT).as_posix()
    removed = [n for n in sys.modules
               if n.split('.')[0] in {'v1gs', 'joint_control', 'joint_v1'}]
    assert not removed, removed
    native = {}
    for name in ['diff_gaussian_rasterization_v1', 'diff_gaussian_rasterization_v1._C',
                 'simple_knn._C', 'fused_ssim', 'fused_ssim_cuda']:
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        assert path.is_relative_to(ROOT / '.runtime'), (name, path)
        native[name] = path.relative_to(ROOT).as_posix()
    record = dict(passed=True, project_modules=locations,
                  native_modules=native, removed_research_imports=removed,
                  note='PyTorch and other installed dependencies are external; project code and native builds are local.')
    output = ROOT / 'validation/dependency-audit.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(passed=True, project_module_count=len(locations),
                         native_module_count=len(native), removed_research_imports=removed)))


if __name__ == '__main__':
    main()
