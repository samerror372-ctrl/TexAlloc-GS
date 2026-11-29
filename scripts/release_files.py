"""Explicit source distribution policy; never copy a whole research workspace."""
from pathlib import Path

ROOT_FILES = {
    '.gitattributes', '.gitignore', 'README.md', 'README.zh-CN.md',
    'LICENSE.md', 'NOTICE.md', 'CITATION.bib', 'CITATION.cff.in', 'CITATION.cff',
    'CONTRIBUTING.md', 'CHANGELOG.md', 'environment.yml', 'requirements.txt',
    'requirements-tested.txt', 'release-metadata.json', 'train.py',
    'render.py', 'metrics.py', 'stable_filter_math.py',
}
SOURCE_DIRS = {
    'arguments', 'configs', 'docs', 'lpipsPyTorch', 'scene', 'scripts',
    'tests', 'texalloc', 'third_party', 'submodules', 'utils', '.github',
}
PUBLIC_RECORDS = {
    'provenance/extracted-sources.json',
    'provenance/upstream-license-sources.json',
    'validation/validation-summary.json', 'validation/reference-equivalence.json',
    'validation/smoke-audit.json', 'validation/fresh-cache-audit.json',
    'validation/dependency-audit.json', 'validation/release-validation.json',
}
SKIP_PARTS = {'.git', '__pycache__', 'build', 'dist', '.build', '.runtime',
              '.venv', '.pytest_cache', '.idea', '.vscode'}
SKIP_SUFFIXES = {'.so', '.o', '.obj', '.pyd', '.dll', '.exe', '.pyc', '.pyo',
                 '.pth', '.pt', '.ply', '.tar', '.zip', '.whl'}


def source_files(root):
    root = Path(root)
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if path.is_symlink():
            raise ValueError('Source distribution must not follow symlinks: ' + str(rel))
        if any(p in SKIP_PARTS or p.endswith('.egg-info') for p in rel.parts):
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        if (len(rel.parts) == 1 and rel.name in ROOT_FILES) or \
                rel.as_posix() in PUBLIC_RECORDS or rel.parts[0] in SOURCE_DIRS:
            yield path
