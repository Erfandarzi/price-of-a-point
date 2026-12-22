"""Restore the original scientific records from the losslessly compressed payload.

Uses only Python's standard library. Existing records are verified, never silently
overwritten. Reproduce.py calls ensure_data() automatically; this script can also
be run before invoking an individual analysis module.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ensure_data(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parent
    root = root.resolve()
    manifest = json.loads((root / 'scientific_data_manifest.json').read_text(encoding='utf8'))
    files = manifest['files']
    targets, missing = {}, set()
    for name, info in files.items():
        parts = PurePosixPath(name)
        if (parts.is_absolute() or '..' in parts.parts or '\\' in name or ':' in name
                or not parts.parts or parts.parts[0] not in {'data', 'logs', 'results'}):
            raise ValueError(f'Invalid scientific-data path: {name}')
        target = root.joinpath(*parts.parts)
        if not target.resolve().is_relative_to(root):
            raise ValueError(f'Scientific-data path escapes package: {name}')
        targets[name] = target
        if target.exists():
            if not target.is_file() or target.stat().st_size != info['bytes'] or digest(target) != info['sha256']:
                raise ValueError(f'Existing record differs from the released record: {name}. Use a fresh extraction.')
        else:
            missing.add(name)
    if not missing:
        print(f'Verified {len(files)} scientific files; no unpacking needed.', flush=True)
        return 0
    payload = root / 'scientific_data.tar.xz'
    if digest(payload) != manifest['archive_sha256']:
        raise ValueError('Scientific-data archive checksum mismatch; extract the submission ZIP again.')
    restored, seen = 0, set()
    with tarfile.open(payload, 'r:xz') as archive:
        for member in archive:
            name = member.name
            if name not in files or name in seen or not member.isfile() or member.size != files[name]['bytes']:
                raise ValueError(f'Unexpected scientific-data archive member: {name}')
            seen.add(name)
            if name not in missing:
                continue
            target = targets[name]
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            temporary = None
            try:
                with archive.extractfile(member) as src, tempfile.NamedTemporaryFile(
                        dir=target.parent, prefix='.unpack-', delete=False) as dst:
                    temporary = Path(dst.name)
                    for block in iter(lambda: src.read(1024 * 1024), b''):
                        h.update(block)
                        dst.write(block)
                if h.hexdigest() != files[name]['sha256']:
                    raise ValueError(f'Restored record checksum mismatch: {name}')
                temporary.replace(target)
                restored += 1
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
    if seen != set(files):
        raise ValueError('Scientific-data archive is missing records.')
    print(f'Restored {restored} scientific files, verified byte for byte by SHA-256.', flush=True)
    return restored


if __name__ == '__main__':
    ensure_data()
