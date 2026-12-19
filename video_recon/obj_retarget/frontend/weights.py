"""Fetch pinned public/gated model files or verify existing local registrations."""
import argparse
import hashlib
import json
from pathlib import Path
from .runtime import PROJECT_ROOT, roots


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def ensure_download_destination(destination):
    destination = Path(destination)
    if destination.is_symlink() or (destination.exists() and any(path.is_symlink() for path in destination.rglob('*'))):
        raise ValueError('Refusing to fetch into locally reused model symlinks; use a fresh OBJ_RETARGET_DATA_ROOT. Existing source weights are preserved.')


def checkpoint_provenance(directory, required_files):
    """Validate required local bytes before GPU allocation, with honest provenance."""
    directory = Path(directory)
    missing = [name for name in required_files if not (directory/name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing checkpoint files before model loading: {missing}')
    files = {name: sha256(directory/name) for name in required_files}
    result = dict(origin='local_files', upstream_revision_verified=False, files=files)
    manifest = directory/'verified_files.json'
    if manifest.is_file():
        record = json.loads(manifest.read_text())
        if isinstance(record, dict) and isinstance(record.get('files'), dict):
            expected = record['files']
            result['declared_source'] = {key: record.get(key) for key in ('repository', 'revision')}
        elif isinstance(record, list):
            expected = {row['file']: row['sha256'] for row in record}
            result['declared_source'] = {'format': 'legacy_local_hash_manifest', 'revision': None}
        else:
            raise ValueError('Unrecognized checkpoint hash manifest; validate it before GPU model loading')
        for name, digest in files.items():
            if expected.get(name) != digest:
                raise ValueError(f'Checkpoint hash mismatch before model loading: {name}')
        result['local_manifest_checked'] = True
    else:
        result['local_manifest_checked'] = False
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['fetch','verify','list'])
    p.add_argument('models',nargs='*',default=['all'])
    a=p.parse_args();manifest=json.loads((PROJECT_ROOT/'environments/weights.json').read_text())
    if a.action=='list':print(json.dumps(manifest,indent=2));return
    selected=list(manifest['models']) if 'all' in a.models else a.models
    unknown=set(selected)-set(manifest['models'])
    if unknown:p.error('Unknown models: '+', '.join(sorted(unknown)))
    data=Path(roots()['data_root']); data.mkdir(parents=True,exist_ok=True)
    for name in selected:
        spec=manifest['models'][name];dest=data/spec['directory']
        if a.action=='fetch':
            ensure_download_destination(dest)
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=spec['repository'],revision=spec['revision'],local_dir=dest,
                              allow_patterns=spec['allow_patterns'],cache_dir=data/'cache/huggingface')
        missing=[item for item in spec['required_files'] if not (dest/item).is_file()]
        if missing:raise SystemExit(f'{name}: missing {missing}; use fetch or place licensed/local files at {dest}')
        verification=dest/'verified_files.json'
        files={str(path.relative_to(dest)):sha256(path) for path in sorted(dest.rglob('*'))
               if path.is_file() and '.cache' not in path.parts and path.name!='verified_files.json'}
        if a.action=='verify':
            if not verification.is_file():raise SystemExit(f'{verification} missing; fetch first, or retain the verification manifest supplied with registered weights')
            existing=json.loads(verification.read_text())
            if not isinstance(existing, dict):
                raise SystemExit(f'{name}: legacy/local manifest has no pinned source revision; use a fresh data root to fetch pinned weights')
            if existing.get('repository')!=spec['repository'] or existing.get('revision')!=spec['revision']:
                raise SystemExit(f'{name}: verification manifest has a different model source revision')
            if existing.get('files')!=files:raise SystemExit(f'{name}: local files do not match verification manifest')
        else:
            verification.write_text(json.dumps(dict(repository=spec['repository'],revision=spec['revision'],files=files),indent=2)+'\n')
        print(f'{name}: {len(files)} files verified at {dest}')


if __name__=='__main__':main()
