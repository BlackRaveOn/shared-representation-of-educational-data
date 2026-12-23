"""Verify the checksums for the published measurements."""
import hashlib
import json
from pathlib import Path


def verify_release(directory):
    root = Path(directory).resolve()
    release = json.loads((root / 'release.json').read_text(encoding='utf-8'))
    files = release['sha256']
    if not files:
        raise ValueError('The release manifest is empty')
    for name, digest in files.items():
        path = (root / name).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f'Invalid measurement path: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Checksum mismatch: {name}')
    return len(files)

