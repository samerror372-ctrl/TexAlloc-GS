"""Dependency-free source, recipe, documentation and release hygiene checks."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import re
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_files import source_files

ROOT = Path(__file__).resolve().parents[1]


def audit(root=ROOT):
    root = Path(root)
    required = [
        'README.md', 'README.zh-CN.md', 'LICENSE.md', 'NOTICE.md',
        'environment.yml', 'requirements-tested.txt', 'release-metadata.json',
        'docs/REPRODUCING.md', 'docs/RELEASE.md', 'docs/THIRD_PARTY.md',
        'scripts/run_benchmark.py', 'scripts/collect_results.py',
        'submodules/rasterizer/cuda_rasterizer/forward.cu',
        'submodules/rasterizer/third_party/glm/glm/glm.hpp',
        'submodules/rasterizer/third_party/glm/copying.txt',
        'submodules/simple-knn/simple_knn.cu', 'submodules/fused-ssim/ssim.cu',
        'third_party/licenses/LPIPS-PyTorch-LICENSE',
        'third_party/licenses/PerceptualSimilarity-LICENSE',
        'third_party/licenses/Taming-3DGS-LICENSE',
        'third_party/licenses/Speedy-Splat-LICENSE',
    ]
    missing = [p for p in required if not (root/p).is_file()]
    if missing:
        raise AssertionError({'missing_source_files': missing})
    cfg = json.loads((root/'configs/texalloc.json').read_text(encoding='utf-8'))
    assert cfg['training']['iterations'] == 30000
    assert cfg['training']['batch_size'] == 2
    assert cfg['training']['mult'] == .5
    assert cfg['training']['scale_rotation_scheduler'] is True
    schedule = cfg['schedule']
    events = {str(t) for t in range(schedule['interval'], schedule['growth_until'],
                                   schedule['interval']) if t > schedule['growth_from']}
    quotas = {}
    for p in sorted((root/'configs/quotas').glob('*.json')):
        value = json.loads(p.read_text(encoding='utf-8'))
        assert set(value) == events, p
        assert all(type(n) is int and n >= 0 for n in value.values()), p
        quotas[p.stem] = sum(value.values())
    assert len(quotas) == 13
    assert sum(quotas[s] for s in ('counter', 'garden', 'truck', 'drjohnson')) == 168134
    patterns = {
        'private_key': re.compile(r'-----BEGIN ' + r'(?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
        'github_token': re.compile(r'gh[pousr]_' + r'[A-Za-z0-9]{30,}'),
        'host_path': re.compile(r'(?:/' + r'home/[^\s/]+/|/m' + r'nt/[a-z]/|[A-Z]:[\\/](?:Users|ubuntu)[\\/])'),
        'credential_assignment': re.compile(
            r'''(?i)(?:api[_-]?key|access[_-]?token|password)\s*=\s*["'][A-Za-z0-9_./+\-]{8,}["']'''),
    }
    findings = []; parsed = 0; local_links = 0
    files = list(source_files(root))
    for p in files:
        rel = p.relative_to(root).as_posix()
        if p.stat().st_size > 5*1024*1024:
            raise AssertionError('Unexpected large source artifact: ' + rel)
        if p.suffix == '.py':
            ast.parse(p.read_text(encoding='utf-8-sig'), filename=rel)
            parsed += 1
        if p.suffix.lower() not in {'.py', '.md', '.txt', '.sh', '.json', '.yml', '.yaml', '.bib', '.in'}:
            continue
        text = p.read_text(encoding='utf-8-sig', errors='replace')
        # Native vendored manuals may contain their authors' historical paths.
        if not rel.startswith('submodules/'):
            for name, pattern in patterns.items():
                if pattern.search(text):
                    findings.append({'file': rel, 'kind': name})
        if p.suffix == '.sh':
            assert '\r' not in p.read_bytes().decode('utf-8'), ('CRLF shell file', rel)
        if p.suffix == '.md' and not rel.startswith('submodules/'):
            for target in re.findall(r'\]\(([^)]+)\)', text):
                if re.match(r'^[a-zA-Z]+:|^#', target):
                    continue
                target = target.split('#', 1)[0]
                assert (p.parent/target).exists(), (rel, target)
                local_links += 1
    assert not findings, findings
    metadata = json.loads((root/'release-metadata.json').read_text(encoding='utf-8'))
    pending = [k for k in ('authors', 'repository_url') if not metadata.get(k)]
    return dict(passed=True, source_files=len(files), python_files_parsed=parsed,
                local_document_links_checked=local_links, bundled_scene_quotas=quotas,
                four_scene_requested_extra_parents=168134,
                known_credential_and_local_path_patterns_found=findings,
                scientific_preset_sha256=hashlib.sha256((root/'configs/texalloc.json').read_bytes()).hexdigest(),
                pending_publication_metadata=pending,
                scope='Static source-distribution check; not an exhaustive security or GPU benchmark audit.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
