"""Build a clean, checksum-verified source tree and ZIP without changing runtime files."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import zipfile
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_release import audit
from release_files import source_files

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path,
                   help='New release directory outside the source tree; existing paths are refused')
    a = p.parse_args(); out = a.output.resolve()
    if out == ROOT or out.is_relative_to(ROOT) or out.exists() or out.with_suffix('.zip').exists():
        raise FileExistsError('Choose a new release location outside the source tree')
    result = audit(ROOT)
    out.mkdir(parents=True)
    entries = []
    for src in source_files(ROOT):
        rel = src.relative_to(ROOT); dst = out/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        entries.append(dict(path=rel.as_posix(), bytes=dst.stat().st_size,
                            sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
    manifest = out/'provenance/source-sha256.json'
    manifest.write_text(json.dumps(dict(description='Release payload; excludes this manifest itself',
                                        files=entries), indent=2)+'\n', encoding='utf-8')
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for file in sorted(out.rglob('*')):
            if file.is_file():
                rel = file.relative_to(out)
                info = zipfile.ZipInfo('TexAlloc-GS/'+rel.as_posix(), (2026, 11, 29, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = (0o100755 if file.suffix == '.sh' else 0o100644) << 16
                z.writestr(info, file.read_bytes())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for row in entries:
            raw = z.read('TexAlloc-GS/'+row['path'])
            assert hashlib.sha256(raw).hexdigest() == row['sha256']
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n', encoding='ascii')
    record = dict(passed=True, release_tree=str(out), archive=str(archive),
                  sha256=digest, source_files=len(entries)+1,
                  archive_bytes=archive.stat().st_size,
                  source_audit=result, payload_crc_and_hashes_verified=True)
    archive.with_suffix('.audit.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
